from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from logging.handlers import QueueListener
from multiprocessing.queues import Queue
from typing import ParamSpec, TextIO, TypeAlias, TypeVar

from typing_extensions import TypeIs

from common.logger.formatting import scoped_logger
from common.streams import capture_messages_from_stream

LogQueue: TypeAlias = "Queue[logging.LogRecord]"

P = ParamSpec("P")
R = TypeVar("R")
T = TypeVar("T")


@contextmanager
def redirect_root_logging(stream: TextIO) -> Generator[None]:
    """Point the root logger's console handlers at 'stream' for the block, e.g. so logs print above a progress bar."""

    def _is_console_handler(handler: logging.Handler) -> TypeIs[logging.StreamHandler[TextIO]]:
        return isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler)

    handlers = [handler for handler in logging.getLogger().handlers if _is_console_handler(handler)]
    saved = [(handler, handler.setStream(stream)) for handler in handlers]
    try:
        yield
    finally:
        for handler, original in saved:
            if original is not None:
                handler.setStream(original)


@contextmanager
def worker_log_listener(queue: LogQueue) -> Generator[None]:
    """Replay records that worker processes put on 'queue' through this process's root logger."""

    class _RootDispatchHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            logging.getLogger().handle(record)

    listener = QueueListener(queue, _RootDispatchHandler(), respect_handler_level=True)
    listener.start()
    try:
        yield
    finally:
        listener.stop()


def capture_stream_logging(
    dest_logger: logging.Logger, scope: str, regex: str | None = None, level: str = "DEBUG"
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """
    Route what the wrapped call prints to stdout (e.g. a C library or a Blender addon) into 'dest_logger',
    keeping only the lines 'regex' matches and tagging them with 'scope'. Works with normal functions.
    """

    def factory(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def inner(*args: P.args, **kwargs: P.kwargs) -> R:
            with (
                scoped_logger(dest_logger, scope),
                capture_messages_from_stream(dest_logger, level, regex),
            ):
                return func(*args, **kwargs)

        return inner

    return factory


def capture_stream_logging_context_manager(
    dest_logger: logging.Logger, scope: str, regex: str | None = None, level: str = "DEBUG"
) -> Callable[[Callable[P, AbstractContextManager[T]]], Callable[P, AbstractContextManager[T]]]:
    """
    Route what the wrapped call prints to stdout (e.g. a C library or a Blender addon) into 'dest_logger',
    keeping only the lines 'regex' matches and tagging them with 'scope'. Works with @contextmangaer.
    """

    def factory(func: Callable[P, AbstractContextManager[T]]) -> Callable[P, AbstractContextManager[T]]:
        @functools.wraps(func)
        def inner(*args: P.args, **kwargs: P.kwargs) -> AbstractContextManager[T]:
            @contextmanager
            def wrapped() -> Generator[T]:
                with (
                    scoped_logger(dest_logger, scope),
                    capture_messages_from_stream(dest_logger, level, regex),
                    func(*args, **kwargs) as result,
                ):
                    yield result

            return wrapped()

        return inner

    return factory
