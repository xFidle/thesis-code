import logging
from collections.abc import Generator
from contextlib import contextmanager
from enum import StrEnum

_RESET_SEQ = "\033[0m"
_COLOR_SEQ = "\033[1;%dm"
_RED, _GREEN, _YELLOW, _BLUE, _CYAN = 1, 2, 3, 4, 6
_COLORS = {"WARNING": _YELLOW, "INFO": _GREEN, "DEBUG": _BLUE, "CRITICAL": _RED, "ERROR": _RED}
_LEVELNAME_WIDTH = max(len(levelname) for levelname in _COLORS)


class ScopePosition(StrEnum):
    FIRST = "FIRST"
    LAST = "LAST"


class ColoredFormatter(logging.Formatter):
    def __init__(self, fmt: str, extra_scopes: list[str], datefmt: str | None = None) -> None:
        super().__init__(fmt, datefmt)
        self.extra_scopes = list(extra_scopes)

    def format(self, record: logging.LogRecord) -> str:
        levelname = record.levelname
        scope = getattr(record, "scope", None)
        scopes = [*([scope] if scope is not None else []), *self.extra_scopes]

        color = _COLOR_SEQ % (30 + _COLORS.get(levelname, 0))
        padding_left, padding_right = self._caluclate_padding(record.levelname)

        record.levelname = f"{padding_left * ' '}{color}{levelname}{_RESET_SEQ}{padding_right * ' '}"
        record.scope = f" {' '.join(f'[{scope}]' for scope in scopes)}" if scopes else ""

        try:
            return super().format(record)
        finally:
            record.levelname = levelname
            record.scope = scope

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        asctime = super().formatTime(record, datefmt)
        color = _COLOR_SEQ % (30 + _CYAN)
        return f"{color}{asctime}{_RESET_SEQ}"

    @staticmethod
    def _caluclate_padding(level: str) -> tuple[int, int]:
        space_left = _LEVELNAME_WIDTH - len(level)
        padding = space_left // 2
        if space_left % 2 == 0:
            padding_left, padding_right = padding, padding
        else:
            padding_left, padding_right = padding + 1, padding
        return padding_left, padding_right


class LoggerScope:
    @staticmethod
    def add(logger: logging.Logger, scope: str, pos: ScopePosition = ScopePosition.LAST) -> None:
        if not any(scope in f.extra_scopes for f in LoggerScope._formatters(logger)):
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
    """Tag every record 'logger' emits inside the block with 'scope'."""
    try:
        LoggerScope.add(logger, scope)
        yield
    finally:
        LoggerScope.remove(logger, scope)
