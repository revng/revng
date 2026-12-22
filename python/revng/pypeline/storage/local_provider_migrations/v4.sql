--
-- This file is distributed under the MIT License. See LICENSE.md for details.
--

-- Replace the `dependencies` table with a combination of 3 tables:
-- * `objects_in_savepoint_range`:
--     a table that stores the objects produced by pipes. This could be
--     flattened into the new `dependencies` table (defined below) but it's
--     kept interned in this table to avoid duplicating a lot of information
-- * `model_paths`:
--     a table used for interning the model path/hash, to avoid repeating the
--     string multiple times. It could be flattened into the `dependencies`
--     table (defined below) but doing so would cause a lot of data duplication
-- * `dependencies`:
--     where the actual invalidation data is stored, with references to the
--     previous two tables to have a compact representation

-- TODO: we should have a test for each INDEX that checks that it's actually
--       used as expected when executing queries

DELETE FROM objects;
DELETE FROM custom_dependencies;
DROP TABLE dependencies;

-- Used by `INVALIDATE_QUERY` to find the rows in `objects` affected by a
-- non-root object
CREATE INDEX objects_configuration_object_savepoint
    ON objects(configuration_hash, object_id, savepoint_id);

-- Used by `INVALIDATE_QUERY` to find the rows in `objects` affected by
-- the root object (which doesn't use object_id)
CREATE INDEX objects_configuration_savepoint
    ON objects(configuration_hash, savepoint_id);

CREATE TABLE objects_in_savepoint_range(
    id                   INTEGER PRIMARY KEY,
    savepoint_id_start   INT NOT NULL,
    savepoint_id_end     INT NOT NULL,
    configuration_hash   TEXT NOT NULL,
    object_id            BLOB NOT NULL,
    UNIQUE (savepoint_id_start, configuration_hash, object_id)
) STRICT;

-- Used by INVALIDATE_QUERY to find rows in `objects_in_savepoint_range` which
-- should by deleted based on the rows in `objects` to prune
CREATE INDEX objects_in_savepoint_range_start_configuration_object
    ON objects_in_savepoint_range(savepoint_id_start, configuration_hash, object_id);

CREATE TABLE model_paths(
    id    INTEGER PRIMARY KEY,
    key   BLOB NOT NULL UNIQUE
) STRICT;

CREATE TABLE dependencies(
    objects_in_savepoint_range_id   INTEGER NOT NULL,
    model_path_id                   INTEGER NOT NULL,
    mask                            INTEGER NOT NULL CHECK (mask > 0),
    PRIMARY KEY (objects_in_savepoint_range_id, model_path_id)
) STRICT, WITHOUT ROWID;

-- Used during invalidation to retrieve rows in the `dependencies` rows given a
-- set of `model_path_id`s. The `mask` and `objects_in_savepint_range_id` are
-- also included to avoid a table lookup to retrieve those.
CREATE INDEX dependencies_by_model_path_id
    ON dependencies(model_path_id, mask, objects_in_savepoint_range_id);
