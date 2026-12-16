#
# This file is distributed under the MIT License. See LICENSE.md for details.
#

import enum

# The singleton registry of subclasses for all classes decorated with `registry`
_REGISTRY_SINGLETON: dict[type, dict[str, type]] = {}


class Singleton(enum.Enum):
    # Any number of subclasses can be registered
    NO = enum.auto()
    # At most one subclass can be registered
    YES = enum.auto()
    # Like YES, but register the base class if no subclass is registered
    FALLBACK_TO_BASE = enum.auto()


def get_registry[T](cls: type[T]) -> dict[str, type[T]]:
    """
    Get the registry of subclasses for a given class which was decorated with
    `registry`.
    """
    if cls not in _REGISTRY_SINGLETON:
        raise TypeError(f'"{cls}" is not a registered class')
    # Clone to avoid mutation
    return dict(_REGISTRY_SINGLETON[cls])


def get_singleton[T](cls: type[T]) -> type[T]:
    """
    Get the singleton subclass for a given class which was decorated with
    `registry`.
    """
    ty_registry = get_registry(cls)
    if len(ty_registry) != 1:
        raise ValueError(
            f"Expected exactly one singleton for {cls}, but found "
            f"{len(ty_registry)}: {list(ty_registry.keys())}"
        )
    # Get the single value from the registry
    return next(iter(ty_registry.values()))


def register_all_subclasses(
    cls: type, *, singleton: Singleton = Singleton.NO, use_name: bool = False
) -> None:
    """
    Register all subclasses of the given class `cls` in the global registry.
    """
    if cls not in _REGISTRY_SINGLETON:
        _REGISTRY_SINGLETON[cls] = {}

    def find_leafs(c: type) -> list[type]:
        """
        Recursively find all leaf subclasses of a given class `c`.
        """
        subclasses = c.__subclasses__()
        if not subclasses:
            return [c]
        leafs = []
        for subclass in subclasses:
            leafs.extend(find_leafs(subclass))
        return leafs

    def register(c: type) -> None:
        key = c.name if use_name else c.__name__  # type: ignore[attr-defined]
        _REGISTRY_SINGLETON[cls][key] = c

    for subclass in cls.__subclasses__():
        for leaf in find_leafs(subclass):
            register(leaf)

    if singleton == Singleton.FALLBACK_TO_BASE and not _REGISTRY_SINGLETON[cls]:
        register(cls)

    if singleton != Singleton.NO and len(_REGISTRY_SINGLETON[cls]) > 1:
        raise ValueError(
            f"Expected exactly one singleton for {cls}, but found "
            f"{len(_REGISTRY_SINGLETON[cls])}: {list(_REGISTRY_SINGLETON[cls].keys())}"
        )
