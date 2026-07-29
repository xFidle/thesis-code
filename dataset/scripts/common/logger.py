import logging
from dataclasses import dataclass

RESET_SEQ = "\033[0m"
COLOR_SEQ = "\033[1;%dm"
BLACK, RED, GREEN, YELLOW, BLUE, MAGENTA, CYAN, WHITE = range(8)
COLORS = {"WARNING": YELLOW, "INFO": GREEN, "DEBUG": BLUE, "CRITICAL": RED, "ERROR": RED}


@dataclass
class LoggerConfig:
    level: str = logging.getLevelName(logging.INFO)
    format_string: str = "%(levelname)s [%(asctime)s] (%(module)s:%(funcName)s:%(lineno)d): %(message)s"


class ColoredFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord):
        levelname = record.levelname
        color = COLOR_SEQ % (30 + COLORS.get(levelname, 0))
        record.levelname = f"{color}{levelname}{RESET_SEQ}"
        return super().format(record)


def configrue_root_logger(logger: logging.Logger, config: LoggerConfig) -> None:
    handler = logging.StreamHandler()
    handler.setLevel(config.level)
    handler.setFormatter(ColoredFormatter(config.format_string))
    logger.setLevel(config.level)
    logger.addHandler(handler)


def setup_root_logger(config: LoggerConfig) -> None:
    logger = logging.getLogger()
    logger.handlers.clear()
    configrue_root_logger(logger, config)
