import logging
from dataclasses import dataclass

RESET_SEQ = "\033[0m"
COLOR_SEQ = "\033[1;%dm"
BLACK, RED, GREEN, YELLOW, BLUE, MAGENTA, CYAN, WHITE = range(8)
COLORS = {"WARNING": YELLOW, "INFO": GREEN, "DEBUG": BLUE, "CRITICAL": RED, "ERROR": RED}
LEVELNAME_WIDTH = max(len(levelname) for levelname in COLORS)


QUIET_LOGGERS = ("urllib3", "charset_normalizer", "httpx", "httpcore", "asyncio", "playwright", "browser_cookie3")


@dataclass
class LoggerConfig:
    level: str = logging.getLevelName(logging.INFO)
    format_string: str = "%(levelname)s [%(asctime)s]:%(scope)s %(message)s"
    quiet_loggers: tuple[str, ...] = QUIET_LOGGERS
    quiet_level: str = logging.getLevelName(logging.WARNING)


class ColoredFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        levelname = record.levelname
        scope = getattr(record, "scope", None)

        color = COLOR_SEQ % (30 + COLORS.get(levelname, 0))
        padding_left, padding_right = self._caluclate_padding(levelname)

        record.levelname = f"{padding_left * ' '}{color}{levelname}{RESET_SEQ}{padding_right * ' '}"
        record.scope = f" ({scope})" if scope is not None else ""
        try:
            return super().format(record)
        finally:
            record.levelname = levelname
            record.scope = scope

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        asctime = super().formatTime(record, datefmt)
        color = COLOR_SEQ % (30 + CYAN)
        return f"{color}{asctime}{RESET_SEQ}"

    @staticmethod
    def _caluclate_padding(level: str) -> tuple[int, int]:
        space_left = LEVELNAME_WIDTH - len(level)
        padding = space_left // 2
        if space_left % 2 == 0:
            padding_left, padding_right = padding, padding
        else:
            padding_left, padding_right = padding + 1, padding
        return padding_left, padding_right


def configure_root_logger(logger: logging.Logger, config: LoggerConfig) -> None:
    handler = logging.StreamHandler()
    handler.setLevel(config.level)
    handler.setFormatter(ColoredFormatter(config.format_string))
    logger.setLevel(config.level)
    logger.addHandler(handler)


def silence_third_party_loggers(config: LoggerConfig) -> None:
    for name in config.quiet_loggers:
        logging.getLogger(name).setLevel(config.quiet_level)


def setup_root_logger(config: LoggerConfig) -> None:
    logger = logging.getLogger()
    logger.handlers.clear()
    configure_root_logger(logger, config)
    silence_third_party_loggers(config)
