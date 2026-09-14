import logging
import os
import re
import sys
import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from logging.handlers import QueueHandler, QueueListener
from multiprocessing.queues import Queue
from typing import Literal

type LogQueue = Queue[logging.LogRecord]

RESET_SEQ = "\033[0m"
COLOR_SEQ = "\033[1;%dm"
BLACK, RED, GREEN, YELLOW, BLUE, MAGENTA, CYAN, WHITE = range(8)
COLORS = {"WARNING": YELLOW, "INFO": GREEN, "DEBUG": BLUE, "CRITICAL": RED, "ERROR": RED}

QUIET_LOGGERS = ("urllib3", "charset_normalizer", "httpx", "httpcore", "asyncio", "playwright", "browser_cookie3")


class ScopePosition(StrEnum):
    FIRST = "FIRST"
    LAST = "LAST"


@dataclass
class LoggerConfig:
    level: str = logging.getLevelName(logging.INFO)
    format_string: str = "[%(levelname)s] [%(asctime)s]:%(scope)s %(message)s"
    quiet_loggers: tuple[str, ...] = QUIET_LOGGERS
    quiet_level: str = logging.getLevelName(logging.WARNING)


class ColoredFormatter(logging.Formatter):
    def __init__(self, fmt: str, extra_scopes: list[str]) -> None:
        super().__init__(fmt)
        self.extra_scopes = list(extra_scopes)

    def format(self, record: logging.LogRecord) -> str:
        levelname = record.levelname
        scope = getattr(record, "scope", None)
        scopes = [*([scope] if scope is not None else []), *self.extra_scopes]

        color = COLOR_SEQ % (30 + COLORS.get(levelname, 0))

        record.levelname = f"{color}{levelname}{RESET_SEQ}"
        record.scope = f" {' '.join(f'[{scope}]' for scope in scopes)}" if scopes else ""

        try:
            return super().format(record)
        finally:
            record.levelname = levelname
            record.scope = scope

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        asctime = super().formatTime(record, datefmt)
        color = COLOR_SEQ % (30 + CYAN)
        return f"{color}{asctime}{RESET_SEQ}"


class LoggerScope:
    @staticmethod
    def add(logger: logging.Logger, scope: str, pos: ScopePosition = ScopePosition.LAST) -> None:
        for f in LoggerScope._formatters(logger):
            match pos:
                case ScopePosition.FIRST:
                    f.extra_scopes.insert(0, scope)
                case ScopePosition.LAST:
                    f.extra_scopes.append(scope)

    @staticmethod
    def remove(logger: logging.Logger, scope: str) -> None:
        for f in LoggerScope._formatters(logger):
            if scope in f.extra_scopes:
                f.extra_scopes.remove(scope)

    @staticmethod
    def _formatters(logger: logging.Logger) -> list[ColoredFormatter]:
        return [
            formatter
            for handler in LoggerScope._handlers(logger)
            if isinstance((formatter := handler.formatter), ColoredFormatter)
        ]

    @staticmethod
    def _handlers(logger: logging.Logger) -> list[logging.Handler]:
        handlers: list[logging.Handler] = []
        current = logger
        while current is not None:
            handlers.extend(current.handlers)
            current = current.parent if current.propagate else None

        return handlers


@contextmanager
def scoped_logger(logger: logging.Logger, scope: str) -> Generator[None]:
    try:
        LoggerScope.add(logger, scope)
        yield
    finally:
        LoggerScope.remove(logger, scope)


type _FD = Literal[1, 2]
_STREAMS = {
    1: sys.stdout,
    2: sys.stderr,
}


@contextmanager
def silence(fd: _FD = 1) -> Generator[None]:
    _STREAMS[fd].flush()
    saved_fd = os.dup(fd)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), fd)
        yield
    finally:
        _STREAMS[fd].flush()
        os.dup2(saved_fd, fd)
        os.close(saved_fd)


@contextmanager
def capture_messages_from_stream(regex: str, logger: logging.Logger, level: str, fd: _FD = 1) -> Generator[None]:
    rexp = re.compile(regex)

    def read() -> None:
        with open(r, "r", buffering=1) as descriptor:
            for line in descriptor:
                rmatch = rexp.match(line)
                if not rmatch:
                    continue

                if rexp.groups == 1:
                    message = rmatch.group(1).rstrip()
                    if not message:
                        continue
                    logger.log(logging._nameToLevel[level], message)  # pyright: ignore[reportPrivateUsage]

                if rexp.groups == 2:
                    rlevel, message = rmatch.group(1).upper(), rmatch.group(2).rstrip()
                    if not rlevel or not message:
                        continue
                    logger.log(logging._nameToLevel[rlevel], message)  # pyright: ignore[reportPrivateUsage]

    _STREAMS[fd].flush()
    r, w = os.pipe()
    saved_fd = os.dup(fd)
    os.dup2(w, fd)
    th = threading.Thread(target=read, daemon=True)
    th.start()

    try:
        yield
    finally:
        _STREAMS[fd].flush()
        os.dup2(saved_fd, fd)
        os.close(saved_fd)
        os.close(w)
        th.join()


def silence_third_party_loggers(config: LoggerConfig) -> None:
    for name in config.quiet_loggers:
        logging.getLogger(name).setLevel(config.quiet_level)


def configure_root_logger(logger: logging.Logger, config: LoggerConfig) -> None:
    handler = logging.StreamHandler()
    handler.setLevel(config.level)
    handler.setFormatter(ColoredFormatter(fmt=config.format_string, extra_scopes=[]))
    logger.setLevel(config.level)
    logger.addHandler(handler)


def setup_root_logger(config: LoggerConfig) -> None:
    logger = logging.getLogger()
    logger.handlers.clear()
    configure_root_logger(logger, config)
    silence_third_party_loggers(config)


def setup_worker_logger(queue: LogQueue, config: LoggerConfig) -> None:
    logger = logging.getLogger()
    logger.handlers.clear()
    logger.setLevel(config.level)
    logger.addHandler(QueueHandler(queue))
    silence_third_party_loggers(config)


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
