import functools
import logging
from collections.abc import Callable

from common.logger import capture_messages_from_stream, scoped_logger


def capture_blender_extension_logging[**P, R](
    dest_logger: logging.Logger, regex: str, level: str = "DEBUG"
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def factory(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def inner(*args: P.args, **kwargs: P.kwargs) -> R:
            with (
                scoped_logger(dest_logger, "BLENDER"),
                capture_messages_from_stream(regex, dest_logger, level, 1),
            ):
                return func(*args, **kwargs)

        return inner

    return factory
