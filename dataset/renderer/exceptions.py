import functools
from collections.abc import Callable


class BlenderError(Exception): ...


def catch_blender_exception[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    @functools.wraps(func)
    def inner(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return func(*args, **kwargs)
        except Exception as e:
            raise BlenderError(e) from e

    return inner
