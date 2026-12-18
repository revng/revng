#
# This file is distributed under the MIT License. See LICENSE.md for details.
#

# It's important that the `cli` submodule is NOT imported here
# as for the cli to work we need to first load the pipebox and then
# load the cli submodules so they can access the custom types

__version__ = "@VERSION@"

from .analysis import Analysis
from .compression import Compression
from .container import Container
from .model import Model, ModelDiff
from .object import Kind, ObjectID
from .storage.storage_provider import StorageProviderFactory
from .task.pipe import Pipe
from .utils.progress import Task
from .utils.registry import Singleton, get_registry, get_singleton, register_all_subclasses


def initialize_pypeline() -> None:
    """
    This function is used to initialize the pypeline module.
    It is has to be called just after importing the pipebox.

    All of this can be done more robustly using `__init_subclass__`,
    but it's not well supported by nanobind, so we are forced to do it
    manually here.
    """
    register_all_subclasses(Analysis, use_name=True)
    register_all_subclasses(Pipe, use_name=True)
    register_all_subclasses(Container, use_name=True)
    register_all_subclasses(Compression, use_name=True)
    register_all_subclasses(Model, singleton=Singleton.YES)
    register_all_subclasses(ModelDiff, singleton=Singleton.YES)
    register_all_subclasses(Kind, singleton=Singleton.YES)
    register_all_subclasses(ObjectID, singleton=Singleton.YES)
    register_all_subclasses(Task, singleton=Singleton.FALLBACK_TO_BASE)
    kind_type = get_singleton(Kind)  # type: ignore[type-abstract]
    kind_type._init_type()

    # This is already initialized by the storage module, but the user might
    # want to add custom storage providers in its pypebox so we should update it
    register_all_subclasses(StorageProviderFactory)
    # Ensure that all schemes are unique
    schemes = {}
    registry = get_registry(StorageProviderFactory)  # type: ignore [type-abstract]
    for factory_type in registry.values():
        if factory_type.scheme() in schemes:
            raise ValueError(f"Duplicate scheme {factory_type.scheme()}")
        schemes[factory_type.scheme()] = factory_type
