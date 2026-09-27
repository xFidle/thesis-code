import logging
from collections.abc import Generator
from contextlib import contextmanager
from logging.handlers import QueueListener
from multiprocessing.queues import Queue
from typing import TextIO, TypeIs

LogQueue = Queue[logging.LogRecord]


@contextmanager
def redirect_root_logging(stream: TextIO) -> Generator[None]:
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
    class _RootDispatchHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            logging.getLogger().handle(record)

    listener = QueueListener(queue, _RootDispatchHandler(), respect_handler_level=True)
    listener.start()
    try:
        yield
    finally:
        listener.stop()
