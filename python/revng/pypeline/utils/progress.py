#
# This file is distributed under the MIT License. See LICENSE.md for details.
#

from __future__ import annotations

from collections.abc import Callable, Collection, Generator

from .registry import get_singleton


class Task:
    """
    Optional pipebox implementation of LLVM's progress Task.
    Use ``with task(count, name) as progress`` and call ``advance`` before
    each step. The default implementation tracks progress without producing
    output.
    In LLVM ``Task``s must be well-nested, due to this it is discouraged to use
    this class in contexts where the execution can be interrupted (e.g. in
    generators or async functions with `await`).
    """

    def __init__(self, total_steps: int | None, name: str = ""):
        if total_steps is not None and total_steps < 0:
            raise ValueError("total_steps must be nonnegative")
        self._total_steps = total_steps
        self._name = name
        self._step_name = ""
        self._step_index = -1
        self._completed = False

    def name(self) -> str:
        return self._name

    def step_name(self) -> str:
        return self._step_name

    def step_index(self) -> int:
        return self._step_index

    def total_steps(self) -> int | None:
        return self._total_steps

    def completed(self) -> bool:
        return self._completed

    def advance(self, name: str = "", single_subtask: bool = False) -> None:
        if self._completed:
            raise RuntimeError("Cannot advance a completed task")
        if self._total_steps is not None and self._step_index + 1 >= self._total_steps:
            raise ValueError("Task has no remaining steps")
        self._step_index += 1
        self._step_name = name

    def complete(self) -> None:
        self._completed = True

    def __enter__(self) -> Task:
        if self.completed():
            raise RuntimeError("Cannot re-enter a completed task")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.complete()


def task(total_steps: int | None, name: str = "") -> Task:
    """Create a task using the optional implementation supplied by the pipebox."""
    return get_singleton(Task)(total_steps, name)


def task_iter[T](
    collection: Collection[T], element_name: Callable[[T], str], name: str = ""
) -> Generator[T]:
    """
    Iterate through a collection while keeping progress.
    As stated in the Task's docstring, it is discouraged to use this in any
    situation that might cause the generator to be interrupted halfway, the best
    way to use this is with a `for` statement.
    """
    with task(len(collection), name) as progress:
        for element in collection:
            progress.advance(element_name(element))
            yield element
