import functools
from collections.abc import Callable
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def reraise_as(error: type[Exception]) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Turn whatever the wrapped call raises into 'error', so a runner can treat it as a survivable failure."""

    def factory(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def inner(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return func(*args, **kwargs)
            except Exception as e:
                raise error(e) from e

        return inner

    return factory
