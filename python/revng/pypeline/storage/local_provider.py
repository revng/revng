#
# This file is distributed under the MIT License. See LICENSE.md for details.
#

from __future__ import annotations

import enum
import json
import os
import re
import shutil
import sqlite3
from collections import defaultdict
from collections.abc import Buffer
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePath
from tempfile import TemporaryDirectory
from typing import AsyncGenerator, Collection, Mapping, cast
from urllib.parse import parse_qsl, urlsplit
from uuid import uuid4

import yaml

from revng.pypeline import __version__ as version
from revng.pypeline.model import Dependencies, Model, ModelDiff
from revng.pypeline.object import ObjectID
from revng.pypeline.pipeline import Pipeline
from revng.pypeline.task.pipe import PipeCustomInvalidation
from revng.pypeline.utils import Locked, crypto_hash
from revng.pypeline.utils.db_migrator import DBMigrator
from revng.pypeline.utils.logger import pypeline_logger
from revng.pypeline.utils.pipeline import get_pipeline_description
from revng.pypeline.utils.progress import task
from revng.pypeline.utils.registry import get_singleton

from .file_provider import FileRequest
from .storage_provider import ContainerLocation, FileStorageEntry, InvalidatedObjects, LockType
from .storage_provider import ObjectsToInvalidate, PipeDependencies, ProjectID, ProjectMetadata
from .storage_provider import SetModelResult, StorageProvider, StorageProviderFactory
from .util import _OBJECTID_MAXSIZE, check_kind_structure, check_object_id_supported_by_sql
from .util import compute_hash, string_is_filename

# This is a binary mask that will be used for invalidation, thanks to the
# binary structure of ObjectID, all children are guaranteed to have the parent
# prefixed, so, to check for all children the check will be
# target_object_id <= checked_object_id <= CONCAT(target_object_id, _OBJECTID_MASK)  # noqa: E800
_OBJECTID_MASK = f"x'{"ff" * _OBJECTID_MAXSIZE}'"

# Regex that matches a UUIDv4 (which is used for `ProjectID`s)
UUID_RE = re.compile(r"^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$")

CREATE_TABLE_INVALIDATE = """
CREATE TEMPORARY TABLE model_dependencies_{uuid}(
    key    BLOB PRIMARY KEY,
    mask   INT NOT NULL
) STRICT;

CREATE TEMPORARY TABLE additional_objects_{uuid}(
    savepoint_id_start   INT NOT NULL,
    savepoint_id_end     INT NOT NULL,
    container_id         TEXT NOT NULL,
    configuration_hash   TEXT NOT NULL,
    object_id            BLOB NOT NULL,
    PRIMARY KEY (savepoint_id_start, savepoint_id_end, container_id,
                 configuration_hash, object_id)
) STRICT;

CREATE TEMPORARY TABLE invalidated_objects_{uuid}(
    object_row_id   INT NOT NULL
) STRICT;
"""

HAS_QUERY = """
SELECT object_id FROM objects
WHERE
  savepoint_id = ?
  AND container_id = ?
  AND configuration_hash = ?
  AND object_id IN ({id_list})"""

GET_QUERY = """
SELECT object_id, content FROM objects
WHERE
  savepoint_id = ?
  AND container_id = ?
  AND configuration_hash = ?
  AND object_id IN ({id_list})"""

PUT_QUERY = """
REPLACE INTO objects(savepoint_id, container_id, configuration_hash, object_id,
 object_id_string, content)
VALUES (?, ?, ?, ?, ?, ?)
"""

PUT_DEPENDENCIES_STATEMENT = """
INSERT INTO dependencies(objects_in_savepoint_range_id, model_path_id, mask) VALUES (?, ?, ?)
ON CONFLICT(objects_in_savepoint_range_id, model_path_id) DO UPDATE SET mask = mask | excluded.mask
WHERE (mask | excluded.mask) != mask
"""

INVALIDATE_QUERY = """
-- Invalidation queries, these takes care, given populated tables
-- `model_dependencies` and `additional_objects`, to remove all the applicable
-- entries from the DB.
-- The structure is such that only the invalidation data is returned to python,
-- everything else lives exclusively on the DB; this saves up in round-trips.
-- Invalidation proceeds in these following phases:
-- 1. Match the entries from the `objects` table that need to be removed (see
--    below), store their `rowid` in the `invalidated_objects` temporary table
-- 2. Delete the dependency rows and `objects_in_savepoint_range` rows generated
--    by objects from (1). Then, unless cleanups are held, delete the
--    `model_paths` entries no longer referenced by any dependency.
-- 3. Actually delete the entries from the `objects` table and return the list
--    to python. This is in a separate variable due to technical reasons.

INSERT INTO invalidated_objects_{uuid}
    -- In most invalidations the `dependencies` and `objects` tables are much
    -- bigger than `model_dependencies` however SQLite is not aware of it. Due
    -- to this it's important to use CROSS JOIN to force SQLite to use the
    -- outermost table (`model_dependencies` and `affected`), normal JOINs can
    -- be reordered by SQLite which can cause slowdowns.
    WITH affected AS MATERIALIZED (
            SELECT savepoint_id_start, savepoint_id_end, configuration_hash, object_id
            FROM model_dependencies_{uuid} AS changes
            CROSS JOIN model_paths ON model_paths.key = changes.key
            CROSS JOIN dependencies ON dependencies.model_path_id = model_paths.id
                                   AND (dependencies.mask & changes.mask) != 0
            JOIN objects_in_savepoint_range
                ON objects_in_savepoint_range.id = dependencies.objects_in_savepoint_range_id
        UNION
            SELECT savepoint_id_start, savepoint_id_end, configuration_hash, object_id
            FROM additional_objects_{uuid}
    )
    -- The logic that decides, given a set of `model_dependencies` and
    -- `additional_objects` (merged in `affected`), which entries from `objects`
    -- will be deleted is as follows:
    -- 1. Have the savepoint be in the savepoint range of the dependency
    -- 2. Have the configuration_hash match
    -- 3. Have the object_id be related to the dependency, this means that,
    --    either:
    --    1. The objects.object_id is the same or a child of affected.object_id
    --    2. The objects.object_id is a parent of affected.object_id

    -- Case 3.1, when affected.object_id is the root: every object is either the
    -- same or a child, so there is no need to check objects.object_id
    SELECT objects.rowid
    FROM affected CROSS JOIN objects
    WHERE affected.object_id = x''
      AND objects.configuration_hash = affected.configuration_hash
      AND objects.savepoint_id BETWEEN affected.savepoint_id_start AND affected.savepoint_id_end
    UNION
    -- Case 3.1, when affected.object_id is not the root. This is simplified by
    -- the structure of ObjectID, so this becomes a range comparison
    -- `affected.object_id <= objects.object_id <= (affected.object_id + mask)`
    SELECT objects.rowid
    FROM affected CROSS JOIN objects
    WHERE affected.object_id != x''
      AND objects.configuration_hash = affected.configuration_hash
      AND objects.object_id >= affected.object_id
      AND objects.object_id <= CAST((affected.object_id || {objectid_mask}) AS BLOB)
      AND objects.savepoint_id BETWEEN affected.savepoint_id_start AND affected.savepoint_id_end
    UNION
    -- Case 3.2. In the general case this would require generating the query
    -- dynamically. For the time being this is specialized for the current
    -- structure where there's only children of root, so the check becomes:
    -- `affected.object_id != x'' AND objects.object_id = x''`
    SELECT objects.rowid
    FROM (
        SELECT DISTINCT savepoint_id_start, savepoint_id_end, configuration_hash
        FROM affected WHERE object_id != x''
    ) AS affected CROSS JOIN objects
    WHERE objects.object_id = x''
        AND objects.configuration_hash = affected.configuration_hash
        AND objects.savepoint_id BETWEEN affected.savepoint_id_start AND affected.savepoint_id_end
;

-- Collect the rows in `objects_in_savepoint_range` which are no longer needed
-- after the objects in `invalidated_objects` are deleted
CREATE TEMPORARY TABLE invalidated_objects_in_savepoint_range_{uuid} AS
    SELECT DISTINCT objects_in_savepoint_range.id
    FROM objects_in_savepoint_range
    JOIN objects ON objects.rowid IN (SELECT object_row_id FROM invalidated_objects_{uuid})
    WHERE objects_in_savepoint_range.savepoint_id_start = objects.savepoint_id
      AND objects_in_savepoint_range.configuration_hash = objects.configuration_hash
      AND objects_in_savepoint_range.object_id = objects.object_id;
"""


# Second part of `INVALIDATE_QUERY`, this is a separate variable due to a
# limitation of the `sqlite3` module that does not return result rows when
# `executescript` is used
INVALIDATE_QUERY_2 = """
DELETE FROM objects
WHERE rowid IN (SELECT object_row_id FROM invalidated_objects_{uuid})
RETURNING object_id, container_id, savepoint_id, configuration_hash;
"""


class CursorWrapper:
    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        self.cursor: sqlite3.Cursor | None = None

    def __enter__(self) -> sqlite3.Cursor:
        assert self.cursor is None
        self.cursor = self.connection.cursor()
        return self.cursor

    def __exit__(self, exc_type, exc_val, exc_tb):
        assert self.cursor is not None
        if exc_type is not None:
            self.connection.rollback()
        else:
            self.connection.commit()
        self.cursor.close()
        return False


class Migrator(DBMigrator):
    def __init__(self, cursor: sqlite3.Cursor):
        super().__init__(
            "pypeline",
            PurePath(self.__module__.replace(".", "/")).parent / "local_provider_migrations",
        )
        self._cursor = cursor

    def _create_tables_if_missing(self):
        self._cursor.execute(
            "CREATE TABLE IF NOT EXISTS "
            "migrations(id INT PRIMARY KEY CHECK (id = 0), version INT NOT NULL) STRICT"
        )

    def _get_last_migration(self) -> int:
        self._cursor.execute("SELECT version FROM migrations WHERE id = 0")
        result = self._cursor.fetchone()
        return 0 if result is None else result[0]

    def _apply_migration(self, version: int, body: str):
        self._cursor.executescript(body)
        self._cursor.execute("REPLACE INTO migrations VALUES (0, ?)", (version,))


def _compute_pipeline_hash(pipeline: Pipeline) -> str:
    description = get_pipeline_description(pipeline)
    return compute_hash(json.dumps(description, sort_keys=True).encode())


def _dense_delete(cursor: sqlite3.Cursor, table: str, condition: str):
    """
    When deleting a large chunk of a table in SQLite, it's faster to copy the
    survivors, truncate the table and copy the records back. This functions
    generates a script that does that.
    """
    surviving = f"surviving_{table}_{uuid4().hex}"
    cursor.executescript(
        f"CREATE TEMPORARY TABLE {surviving} AS SELECT * FROM {table} WHERE {condition};"
        f"DELETE FROM {table};"
        f"INSERT INTO {table} SELECT * FROM {surviving};"
        f"DROP TABLE {surviving};"
    )


_FactoryStorage = tuple["LocalStorageProvider", TemporaryDirectory | None]


class LocalStorageProviderFactory(StorageProviderFactory):
    def __init__(self, url: str):
        parsed_url = urlsplit(url)
        assert parsed_url.scheme == "local"
        # Check that netlock (`user:pass@host`), path and fragment (`#frag`) are all empty
        assert (parsed_url.netloc, parsed_url.path, parsed_url.fragment) == ("", "", "")
        query = dict(parse_qsl(parsed_url.query, keep_blank_values=True))
        assert set(query) - {"inline", "temporary", "multiproject"} == set()
        self.inline = "inline" in query
        self.temporary = "temporary" in query
        self.multiproject = "multiproject" in query
        assert ((self.inline or self.multiproject) + self.temporary) <= 1
        self.providers: Locked[dict[ProjectID | None, Locked[_FactoryStorage]]] = Locked({})

    @classmethod
    def scheme(cls) -> str:
        return "local"

    def get_notification_websocket(self) -> str | None:
        return None

    def init(self, directory: Path, overwrite: bool):
        assert not self.multiproject
        model_type = get_singleton(Model)  # type: ignore [type-abstract]
        model_name = model_type.model_name()
        model_path = directory / model_name
        if model_path.exists() and not overwrite:
            return False
        # Create the model file, clobbering any existing one when overwrite is set
        model_path.write_text("")
        return True

    def _find_model(self, project_id: str | None, base_directory: Path) -> Path | None:
        # Figure out how the model should be name
        model_type = get_singleton(Model)  # type: ignore [type-abstract]
        model_name = model_type.model_name()
        if self.multiproject and project_id is not None:
            assert model_name.count(".") in (0, 1)
            if model_name.count(".") == 1:
                model_filename, model_extension = model_name.rsplit(".", 1)
                model_name = f"{model_filename}-{project_id}.{model_extension}"
            else:
                model_name = f"{model_name}-{project_id}"

        # Find the model in the current directory or any of its parents
        directory = base_directory
        while True:
            pypeline_logger.debug_log(f'Searching for model at "{directory / model_name}"')
            if (directory / model_name).exists():
                break
            if directory == directory.parent:
                return None
            directory = directory.parent

        model_path = directory / model_name
        pypeline_logger.debug_log(f'Model "{model_name}" found at "{model_path}"')
        return model_path

    def _create_provider(
        self, project_id: str | None, base_directory: Path, cache_dir: str, pipeline_hash: str
    ):
        model_path = self._find_model(project_id, base_directory)
        if model_path is None:
            model_type = get_singleton(Model)  # type: ignore [type-abstract]
            raise FileNotFoundError(f"Model file {model_type.model_name()} not found")
        # Compute the hash of the model path as a tentative unique identifier for the project
        # TODO: we are relying on the *absolute* model path, which means that if the
        # user moves the project around, it will be treated as a different project
        # and caches will be recomputed, and most importantly, if someone deletes
        # the project and creates a new one at the same path, it will reuse the
        # old cache.
        if self.inline:
            cache_path = (model_path.parent / ".cache").resolve()
            cache_path.mkdir(parents=True, exist_ok=True)
            if self.multiproject and project_id is not None:
                # TODO: we could make the database projectID-aware, at that
                #       point we don't need a different file for each projectID
                db_path = cache_path / f"{project_id}-data.sqlite"
            else:
                db_path = cache_path / "data.sqlite"
        else:
            cache_path = Path(cache_dir)
            db_name = crypto_hash(str(model_path)) + ".sqlite"
            db_path = Path(cache_dir) / db_name

        pypeline_logger.debug_log(f'Using DB "{db_path}"')
        provider = LocalStorageProvider(db_path, model_path, cache_path, pipeline_hash)
        return (provider, None)

    def _create_temporary_provider(self, pipeline_hash: str):
        model_type = get_singleton(Model)  # type: ignore [type-abstract]
        model_name = model_type.model_name()

        temporary_dir = TemporaryDirectory()
        temp_dir_path = Path(temporary_dir.name)
        (temp_dir_path / model_name).touch()
        (temp_dir_path / "cache").mkdir()

        storage_provider = LocalStorageProvider(
            db_path=temp_dir_path / "db.sqlite",
            model_path=temp_dir_path / model_name,
            cache_dir=temp_dir_path / "cache",
            pipeline_hash=pipeline_hash,
        )

        return (storage_provider, temporary_dir)

    @asynccontextmanager
    async def get(
        self,
        base_directory: Path,
        pipeline: Pipeline,
        lock_type: LockType,
        project_id: ProjectID | None,
        token: str | None,
        cache_dir: str | None,
    ) -> AsyncGenerator[StorageProvider]:
        if not self.temporary:
            assert cache_dir is not None, "Cache directory must be provided"
        if project_id is not None and not (self.temporary or self.multiproject):
            raise ValueError("By default LocalStorageProvider supports only one project")
        if project_id is not None and not UUID_RE.match(project_id):
            raise ValueError("ProjectIDs must be UUIDs")

        # Get or create the provider for the given project ID
        async with self.providers() as providers:
            project_provider: Locked[_FactoryStorage] | None = providers.get(project_id)
            # If the provider is not found, create a new one and put it in a lock
            if project_provider is None:
                pipeline_hash = _compute_pipeline_hash(pipeline)
                if self.temporary:
                    project_provider = Locked(self._create_temporary_provider(pipeline_hash))
                else:
                    project_provider = Locked(
                        self._create_provider(
                            project_id, base_directory, cast(str, cache_dir), pipeline_hash
                        )
                    )
                providers[project_id] = project_provider

        # Release the global lock and acquire the project-specific one so other
        # projects can proceed in parallel
        async with project_provider() as provider:
            yield provider[0]

    def model_path(self, base_directory: Path) -> Path | None:
        return self._find_model(None, base_directory)


class _MetadataUpdate(enum.Enum):
    FETCH = enum.auto()
    OBJECT_SAVE = enum.auto()
    MODEL_SAVE = enum.auto()


class LocalStorageProvider(StorageProvider):
    """StorageProvider implementation with backing sqlite3 db"""

    def __init__(self, db_path: str | Path, model_path: Path, cache_dir: Path, pipeline_hash: str):
        check_kind_structure()
        self._model_path = model_path
        self._model_directory = self._model_path.parent.resolve()
        self._cache_dir = cache_dir
        self._model_type = get_singleton(Model)  # type: ignore[type-abstract]
        # Whether a `hold_cleanups` context is active
        self._cleanups_held = False

        self._connection = sqlite3.connect(db_path, autocommit=False)
        self._configure_connection()
        self._init_tables()
        self.epoch = self._get_epoch()

        self._check_version_and_pipeline_hash(pipeline_hash)

    def _configure_connection(self):
        # By default sqlite has a memory page cache of 2MB. Testing with
        # real-world binaries shows that this is not ideal since the
        # `dependencies` table can be much larger, causing a lot of reads.
        # Increase the cache to 128MB, which is still an acceptable amount of
        # RAM usage and shows a speedup of about 20%. The value is negative,
        # which means kibibytes rather than pages.
        self._connection.execute(f"PRAGMA cache_size = -{128 * 1024}")

    def _cursor(self) -> CursorWrapper:
        return CursorWrapper(self._connection)

    def _init_tables(self):
        with self._cursor() as cursor:
            migrator = Migrator(cursor)
            migrator.migrate()

    def _check_version_and_pipeline_hash(self, pipeline_hash: str):
        with self._cursor() as cursor:
            cursor.execute("SELECT version, pipeline_hash FROM project WHERE id is 0")
            db_version, db_pipeline_hash = cursor.fetchone()

        if (db_version is not None and db_version != version) or (
            db_pipeline_hash is not None and db_pipeline_hash != pipeline_hash
        ):
            self.prune_objects()

        # We either never wrote the version field or we just pruned all objects
        # because of a version mismatch. In both cases write the current
        # version string.
        if db_version != version or db_pipeline_hash != pipeline_hash:
            with self._cursor() as cursor:
                cursor.execute(
                    "UPDATE project SET version = ?, pipeline_hash = ? WHERE id is 0",
                    (version, pipeline_hash),
                )

    def _write_metadata(self, cursor: sqlite3.Cursor, type_: _MetadataUpdate):
        change_column = {
            _MetadataUpdate.FETCH: "last_fetch",
            _MetadataUpdate.OBJECT_SAVE: "last_object_save",
            _MetadataUpdate.MODEL_SAVE: "last_model_save",
        }[type_]

        cursor.execute(
            f"UPDATE project SET {change_column} = ?, epoch = ? WHERE id is 0",
            (datetime.now(timezone.utc).timestamp(), self.epoch),
        )

    def _get_epoch(self) -> int:
        # Try to get the epoch from the DB
        with self._cursor() as cursor:
            cursor.execute("SELECT epoch FROM project WHERE id is 0")
            return cursor.fetchone()[0]

    def has(
        self,
        location: ContainerLocation,
        keys: Collection[ObjectID],
    ) -> list[ObjectID]:
        if len(keys) == 0:
            return []

        # NOTE: possible SQL injection, sqlite has a limit on parameters. If it
        # can't be avoided chunk selects by 999 values
        id_list = ",".join([f"x'{key.to_bytes().hex()}'" for key in keys])
        with self._cursor() as cursor:
            cursor.execute(
                HAS_QUERY.format(id_list=id_list),
                (location.savepoint_id, location.container_id, location.configuration_id),
            )
            result = cursor.fetchall()

        obj_id_type: type[ObjectID] = get_singleton(ObjectID)  # type: ignore[type-abstract]
        return [obj_id_type.from_bytes(x[0]) for x in result]

    def get(
        self,
        location: ContainerLocation,
        keys: Collection[ObjectID],
    ) -> dict[ObjectID, bytes]:
        if len(keys) == 0:
            return {}

        # NOTE: possible SQL injection, sqlite has a limit on parameters. If it
        # can't be avoided chunk selects by 999 values
        id_list = ",".join([f"x'{key.to_bytes().hex()}'" for key in keys])
        with self._cursor() as cursor:
            cursor.execute(
                GET_QUERY.format(id_list=id_list),
                (location.savepoint_id, location.container_id, location.configuration_id),
            )
            result = cursor.fetchall()
        obj_id_type: type[ObjectID] = get_singleton(ObjectID)  # type: ignore[type-abstract]
        return {obj_id_type.from_bytes(x[0]): x[1] for x in result}

    def add_objects(
        self,
        dependencies: list[PipeDependencies],
        objects: Mapping[ContainerLocation, Mapping[ObjectID, Buffer]],
    ) -> None:
        with task(5, "Store objects") as progress, self._cursor() as cursor:
            progress.advance("Collect dependencies")
            # Coalesce masks before SQL and resolve each dependency object once
            # per batch.
            # TODO: we could move the mask merging to be a responsibility of the
            #       pipes, this would avoid having this coalescing here.
            dependency_objects: dict[tuple[int, int, str, bytes], dict[bytes, int]] = {}
            for dependency in dependencies:
                for _, object_id, (key, mask) in dependency.dependencies:
                    check_object_id_supported_by_sql(object_id)
                    dependency_object = (
                        dependency.savepoints_range.start,
                        dependency.savepoints_range.end,
                        dependency.configuration,
                        object_id.to_bytes(),
                    )
                    masks = dependency_objects.setdefault(dependency_object, {})
                    masks[key] = masks.get(key, 0) | mask

            # Intern keys once per batch. Invalidation removes the dictionary
            # entries no longer referenced by any dependency.
            progress.advance("Intern dependency keys")
            incoming_keys = f"incoming_dependency_keys_{uuid4().hex}"
            cursor.execute(
                f"CREATE TEMPORARY TABLE {incoming_keys}(key BLOB PRIMARY KEY) "
                "STRICT, WITHOUT ROWID"
            )
            cursor.executemany(
                f"INSERT INTO {incoming_keys} VALUES (?)",
                ((key,) for key in {key for masks in dependency_objects.values() for key in masks}),
            )
            cursor.execute(
                f"INSERT INTO model_paths(key) SELECT key FROM {incoming_keys} "
                "WHERE true ON CONFLICT(key) DO NOTHING"
            )
            cursor.execute(
                f"SELECT keys.key, keys.id FROM {incoming_keys} AS incoming "
                "CROSS JOIN model_paths AS keys ON keys.key = incoming.key"
            )
            key_ids = dict(cursor.fetchall())
            cursor.execute(f"DROP TABLE {incoming_keys}")

            progress.advance("Store dependency masks")
            for dependency_object, masks in dependency_objects.items():
                cursor.execute(
                    "INSERT INTO objects_in_savepoint_range(savepoint_id_start, savepoint_id_end, "
                    "configuration_hash, object_id) VALUES (?, ?, ?, ?) "
                    # RETURNING only returns changed rows, here `SET id = id` is
                    # used to force the rows to be returned even the row is
                    # already present in the table
                    "ON CONFLICT DO UPDATE SET id = id RETURNING id",
                    dependency_object,
                )
                dependency_object_id = cursor.fetchone()[0]
                cursor.executemany(
                    PUT_DEPENDENCIES_STATEMENT,
                    ((dependency_object_id, key_ids[key], mask) for key, mask in masks.items()),
                )

            progress.advance("Store custom dependencies")
            for dependency in dependencies:
                # Save custom dependencies
                cursor.executemany(
                    "REPLACE INTO custom_dependencies VALUES (?, ?, ?, ?, ?)",
                    (
                        (
                            dependency.pipe_id,
                            dependency.configuration,
                            index,
                            object_id.to_bytes(),
                            bytes(invalidation_blob),
                        )
                        for index, container_data in enumerate(dependency.custom_invalidation)
                        for object_id, invalidation_blob in container_data
                    ),
                )

            # Save objects
            progress.advance("Store object contents")
            for location, objects_set in objects.items():
                cursor.executemany(
                    PUT_QUERY,
                    (
                        (
                            location.savepoint_id,
                            location.container_id,
                            location.configuration_id,
                            object_id.to_bytes(),
                            object_id.serialize(),
                            bytes(content),
                        )
                        for object_id, content in objects_set.items()
                    ),
                )

            # Write metadata
            self._write_metadata(cursor, _MetadataUpdate.OBJECT_SAVE)

    def _invalidate(
        self, invalidation_list: Dependencies, additional_objects: list[ObjectsToInvalidate]
    ) -> InvalidatedObjects:
        if len(invalidation_list) == 0 and len(additional_objects) == 0:
            return {}

        object_id_type: type[ObjectID] = get_singleton(ObjectID)  # type: ignore[type-abstract]
        # Generate a random UUID, this will be needed to create a unique temporary table
        table_uuid = uuid4().hex
        # The result that will be returned by this function
        invalidated: InvalidatedObjects = defaultdict(set)
        with task(4, "Invalidate objects") as progress, self._cursor() as cursor:
            progress.advance("Prepare changed dependencies")
            # Create the required tables for invalidations, all prefixed with
            # UUID, these are:
            # * model_dependencies_{UUID}: input `model_dependencies`
            # * additional_objects_{UUID}: input `additional_objects`
            # * invalidated_objects_{UUID}: the list of rowids that have been
            #     invalidated. This is used internally by the queries.
            cursor.executescript(CREATE_TABLE_INVALIDATE.format(uuid=table_uuid))
            # Pour our input data into the temporary tables
            masks: dict[bytes, int] = {}
            for key, mask in invalidation_list:
                masks[key] = masks.get(key, 0) | mask
            cursor.executemany(
                f"INSERT INTO model_dependencies_{table_uuid} VALUES (?, ?)", masks.items()
            )
            for object_set in additional_objects:
                for object_ in object_set.objects:
                    cursor.execute(
                        f"REPLACE INTO additional_objects_{table_uuid} VALUES (?, ?, ?, ?, ?)",
                        (
                            object_set.savepoint_range.start,
                            object_set.savepoint_range.end,
                            object_set.container_id,
                            object_set.configuration_id,
                            object_.to_bytes(),
                        ),
                    )

            # Run the actual invalidation (see the comments in
            # `INVALIDATE_QUERY` for an explanation of how it selects the
            # objects to remove)
            progress.advance("Select affected objects")
            cursor.executescript(
                INVALIDATE_QUERY.format(objectid_mask=_OBJECTID_MASK, uuid=table_uuid)
            )

            # Delete the affected rows from the `dependencies` and
            # `objects_in_savepoint_range` tables starting from the
            # `invalidated_objects_in_savepoint_range` table. Since this table
            # can be quite big, different strategies are used when deleting
            # rows.
            progress.advance("Delete dependency rows")
            select_dependency_object_ids = (
                f"SELECT id FROM invalidated_objects_in_savepoint_range_{table_uuid}"
            )
            # Get the number of rows that would be deleted in the `dependency` table
            cursor.execute(
                "SELECT count(*) FROM dependencies "
                f"WHERE objects_in_savepoint_range_id IN ({select_dependency_object_ids})"
            )
            if (affected_dependencies_rows := cursor.fetchone()[0]) > 0:
                # Get the size of the whole `dependencies` table
                total_dependencies_rows = cursor.execute(
                    "SELECT count(*) FROM dependencies"
                ).fetchone()[0]
                if affected_dependencies_rows == total_dependencies_rows:
                    # Everything is deleted, just truncate the table
                    cursor.execute("DELETE FROM dependencies")
                elif affected_dependencies_rows >= total_dependencies_rows * 0.9:
                    # If more than 90% of the table needs to be deleted then it's faster
                    # to copy the survivors in a temporary table, truncate the original
                    # one and then re-copy the survivors back
                    _dense_delete(
                        cursor,
                        "dependencies",
                        f"objects_in_savepoint_range_id NOT IN ({select_dependency_object_ids})",
                    )
                else:
                    # Perform an ordinary DELETE
                    cursor.execute(
                        "DELETE FROM dependencies "
                        f"WHERE objects_in_savepoint_range_id IN ({select_dependency_object_ids})"
                    )
            cursor.execute(
                "DELETE FROM objects_in_savepoint_range "
                f"WHERE id IN ({select_dependency_object_ids})"
            )
            cursor.execute(f"DROP TABLE invalidated_objects_in_savepoint_range_{table_uuid}")

            # Remove all entries in the `model_paths` table that are unused
            if not self._cleanups_held:
                self._delete_unused_keys(cursor)

            # Due to a limitation of sqlite3 only `execute` returns rows,
            # whereas executescript does not
            progress.advance("Delete object contents")
            cursor.execute(INVALIDATE_QUERY_2.format(uuid=table_uuid))
            # Read the returned rows (the invalidated objects) and insert them
            # into the `invalidated` dictionary
            for row in cursor:
                object_id = row[0]
                location = ContainerLocation(
                    container_id=row[1],
                    savepoint_id=row[2],
                    configuration_id=row[3],
                )
                invalidated[location].add(object_id_type.from_bytes(object_id))

            # DROP the temporary tables as they are no longer needed
            cursor.execute(f"DROP TABLE additional_objects_{table_uuid};")
            cursor.execute(f"DROP TABLE model_dependencies_{table_uuid};")
            cursor.execute(f"DROP TABLE invalidated_objects_{table_uuid};")
            # Write the last_change field
            self._write_metadata(cursor, _MetadataUpdate.OBJECT_SAVE)
        return dict(invalidated)

    @staticmethod
    def _delete_unused_keys(cursor: sqlite3.Cursor):
        cursor.execute(
            "DELETE FROM model_paths WHERE NOT EXISTS "
            "(SELECT 1 FROM dependencies WHERE dependencies.model_path_id = model_paths.id)"
        )

    @contextmanager
    def hold_cleanups(self):
        self._cleanups_held = True
        try:
            yield
        finally:
            self._cleanups_held = False
            with self._cursor() as cursor:
                self._delete_unused_keys(cursor)

    def prune_objects(self):
        with self._cursor() as cursor:
            cursor.execute("DELETE FROM objects")
            cursor.execute("DELETE FROM dependencies")
            cursor.execute("DELETE FROM objects_in_savepoint_range")
            cursor.execute("DELETE FROM model_paths")
            cursor.execute("DELETE FROM custom_dependencies")
            self._write_metadata(cursor, _MetadataUpdate.OBJECT_SAVE)

    def get_epoch(self) -> int:
        return self.epoch

    def get_model(self) -> tuple[Model, int]:
        model, changed = self._model_type.deserialize(
            self._model_path.read_bytes(), str(self._model_path)
        )
        if changed:
            self.prune_objects()
            self._write_model(model)
        return (model, self.epoch)

    def unprocessed_model_changes(self) -> tuple[ModelDiff, bytes | None]:
        model_diff_type = get_singleton(ModelDiff)  # type: ignore[type-abstract]
        # Cheap gate: only run a full diff when the model file actually changed.
        with self._cursor() as cursor:
            cursor.execute(
                "SELECT model_hash, model_mtime, last_seen_model FROM project WHERE id is 0"
            )
            stored_hash, stored_mtime, last_seen_blob = cursor.fetchone()

        # No baseline yet (fresh project or freshly migrated DB): adopt the
        # current on-disk model as the baseline. This is the first time the
        # model is loaded, so the caches are still empty and there is nothing
        # to reconcile.
        if last_seen_blob is None:
            model_bytes = self._model_path.read_bytes()
            with self._cursor() as cursor:
                cursor.execute(
                    "UPDATE project SET model_hash = ?, model_mtime = ?, last_seen_model = ?"
                    " WHERE id is 0",
                    (compute_hash(model_bytes), self._model_path.stat().st_mtime, model_bytes),
                )
            return model_diff_type(), None

        model_mtime = self._model_path.stat().st_mtime
        # WARNING: a content change that leaves the mtime untouched would be
        #   missed here.
        if stored_mtime == model_mtime:
            return model_diff_type(), None

        current_bytes = self._model_path.read_bytes()
        if compute_hash(current_bytes) == stored_hash:
            # Only the mtime moved, the content is unchanged: refresh the mtime
            # so we can skip hashing next time.
            with self._cursor() as cursor:
                cursor.execute("UPDATE project SET model_mtime = ? WHERE id is 0", (model_mtime,))
            return model_diff_type(), None

        # The content changed: diff the baseline against the current model and
        # return the raw bytes alongside it.
        last_seen, _ = self._model_type.deserialize(bytes(last_seen_blob))
        current_model, _ = self._model_type.deserialize(current_bytes)
        return last_seen.diff(current_model), current_bytes

    def set_model(
        self,
        new_model: Model,
        changed_dependencies: Dependencies,
        custom_invalidations: list[ObjectsToInvalidate],
        model_bytes: bytes | None = None,
    ) -> SetModelResult:
        invalidated = self._invalidate(changed_dependencies, custom_invalidations)
        # `model_bytes` is set when the change already happened on disk (a
        # hand-edited file): adopt those exact bytes so the edit is not rewritten
        # in canonical form. Otherwise serialize the model we were given.
        if model_bytes is None:
            model_bytes = new_model.serialize()
        self._write_model_bytes(model_bytes)
        self._send_local_invalidation(invalidated, self.epoch)
        return SetModelResult(self.epoch, invalidated)

    def _write_model(self, new_model: Model) -> int:
        return self._write_model_bytes(new_model.serialize())

    def _write_model_bytes(self, model_bytes: bytes) -> int:
        # Rewrite the file only when its content differs, so adopting bytes that
        # already match what is on disk leaves the file (and its formatting)
        # untouched.
        if self._model_path.read_bytes() != model_bytes:
            self._model_path.write_bytes(model_bytes)

        # Refresh the baseline (hash, mtime, last_seen) so that
        # unprocessed_model_changes() does not re-detect this same content.
        with self._cursor() as cursor:
            cursor.execute(
                "UPDATE project SET model_hash = ?, model_mtime = ?, last_seen_model = ?"
                " WHERE id is 0",
                (compute_hash(model_bytes), self._model_path.stat().st_mtime, model_bytes),
            )
            self.epoch += 1
            self._write_metadata(cursor, _MetadataUpdate.MODEL_SAVE)
            return self.epoch

    def metadata(self) -> ProjectMetadata:
        columns = ("version", "last_fetch", "last_object_save", "last_model_save")
        with self._cursor() as cursor:
            cursor.execute(f"SELECT {", ".join(columns)} FROM project WHERE id is 0")
            result = cursor.fetchone()

        return ProjectMetadata(
            version=result[0],
            pipeline_description_hash="",
            last_fetch=datetime.fromtimestamp(result[1], timezone.utc),
            last_object_save=datetime.fromtimestamp(result[2], timezone.utc),
            last_model_save=datetime.fromtimestamp(result[3], timezone.utc),
        )

    def _assert_no_overwrite(self, filename: str):
        """Checks that the filename will not overwrite a file in the model directory"""
        path = self._model_directory / filename
        if path.exists():
            raise ValueError(f"{path!s} already exists")

    def put_files_in_storage(self, files: list[FileStorageEntry]) -> list[str]:
        result = []
        for file in files:
            if not string_is_filename(file.name):
                raise ValueError(f"{file.name} is not a valid filename")

            if file.contents is not None:
                self._assert_no_overwrite(file.name)
                file_path = self._model_directory / file.name
                file_path.write_bytes(file.contents)
                hash_ = compute_hash(file.contents)

            elif file.path is not None:
                if file.path.parent.resolve() != self._model_directory:
                    # If here, the file is not in the directory where the model
                    # is present, copy it there
                    self._assert_no_overwrite(file.path.name)
                    file_path = self._model_directory / file.path.name
                    shutil.copy2(file.path, file_path)
                else:
                    file_path = file.path

                hash_ = compute_hash(file_path)

            self._write_link_file(file_path, hash_)
            result.append(hash_)

        return result

    def get_files_from_storage(self, requests: list[FileRequest]) -> dict[str, bytes]:
        return {r.hash: self._find_file(r).read_bytes() for r in requests}

    def _write_link_file(self, path: Path, hash_: str):
        link_file = self._cache_dir / f"resources/{hash_}.link"
        link_file.parent.mkdir(parents=True, exist_ok=True)

        data = {}
        if link_file.is_file():
            data = yaml.safe_load(link_file.read_text())

        paths = {Path(p) for p in data.get("PathHints", [])}
        paths.add(path.resolve())
        paths.add(path.relative_to(self._model_directory, walk_up=True))

        mtimes = [data.get("ModifiedTime", 0)]
        for path_element in paths:
            try:
                stat = path_element.stat()
            except (OSError, ValueError):
                continue

            mtimes.append(stat.st_mtime)

        data = {"PathHints": [str(p) for p in paths], "ModifiedTime": max(mtimes)}
        link_file.write_text(yaml.safe_dump(data))

    def _find_file(self, request: FileRequest) -> Path:
        link_file = self._cache_dir / f"resources/{request.hash}.link"
        if link_file.is_file():
            data = yaml.safe_load(link_file.read_text())

            # Read the `PathHints` list, normalize the entries to all absolute paths
            found_paths: list[Path] = []
            for path in data["PathHints"]:
                path_path = Path(path)
                if not path_path.is_absolute():
                    path_path = (self._model_directory / path_path).resolve()

                try:
                    if path_path.is_file():
                        found_paths.append(path_path)
                except OSError:
                    pypeline_logger.debug_log(f"Skipping missing path {path_path!s}")

            # Try and find a file from found_paths that matches the `ModifiedTime`
            mtime = data["ModifiedTime"]
            for path in found_paths:
                if path.stat().st_mtime == mtime:
                    return path

            # If here none of the found_paths matched mtime, try and update it
            for path in found_paths:
                if compute_hash(path) == request.hash:
                    data["ModifiedTime"] = path.stat().st_mtime
                    link_file.write_text(yaml.safe_dump(data))
                    return path

        # If here, none of the paths in found_paths had a matching hash
        # First check if there is a file in the model directory that matches
        if request.name is not None:
            maybe_file = self._model_directory / request.name
            if self._compare_file(maybe_file, request):
                self._write_link_file(maybe_file, request.hash)
                return maybe_file

        # If here, as a last resort, scan the entire model directory to try and
        # find the file
        with os.scandir(self._model_directory) as scan_iter:
            for entry in scan_iter:
                entry_path = Path(entry.path)
                if entry.is_file() and self._compare_file(entry_path, request):
                    self._write_link_file(entry_path, request.hash)
                    return entry_path

        # If here, no file has been found, throw an exception
        raise ValueError("Could not find a suitable file")

    @staticmethod
    def _compare_file(path: Path, request: FileRequest) -> bool:
        return (
            path.is_file()
            and (request.size is None or path.stat().st_size == request.size)
            and compute_hash(path) == request.hash
        )

    def get_custom_invalidation_data(
        self, pipe_id: int, configuration_hash: str
    ) -> PipeCustomInvalidation:
        with self._cursor() as cursor:
            cursor.execute(
                "SELECT argument_index, object_id, data FROM custom_dependencies"
                " WHERE pipe_id = ? AND configuration_hash = ?",
                (pipe_id, configuration_hash),
            )
            sql_result = cursor.fetchall()

        if len(sql_result) == 0:
            return []

        index_size = max(x[0] for x in sql_result)
        obj_id_type: type[ObjectID] = get_singleton(ObjectID)  # type: ignore[type-abstract]
        result: list[list[tuple[ObjectID, bytes]]] = [[] for _ in range(index_size + 1)]
        for argument_index, object_id, data in sql_result:
            result[argument_index].append((obj_id_type.from_bytes(object_id), data))

        return result
