from __future__ import annotations

import logging
from logging.handlers import QueueHandler

from pydantic import BaseModel

from common.logger.formatting import ColoredFormatter
from common.logger.routing import LogQueue

QUIET_LOGGERS = ("urllib3", "charset_normalizer", "httpx", "httpcore", "asyncio", "playwright", "browser_cookie3")


class LoggerConfig(BaseModel):
    level: str = logging.getLevelName(logging.INFO)
    format_string: str = "%(levelname)s [%(asctime)s]:%(scope)s %(message)s"
    date_format: str = "%Y-%m-%d %H:%M:%S"
    quiet_loggers: tuple[str, ...] = QUIET_LOGGERS
    quiet_level: str = logging.getLevelName(logging.WARNING)


def silence_third_party_loggers(config: LoggerConfig) -> None:
    for name in config.quiet_loggers:
        logging.getLogger(name).setLevel(config.quiet_level)


def setup_root_logger(config: LoggerConfig) -> None:
    logger = logging.getLogger()
    logger.handlers.clear()
    handler = logging.StreamHandler()
    handler.setLevel(config.level)
    handler.setFormatter(ColoredFormatter(fmt=config.format_string, extra_scopes=[], datefmt=config.date_format))
    logger.setLevel(config.level)
    logger.addHandler(handler)
    silence_third_party_loggers(config)


def setup_worker_logger(queue: LogQueue, config: LoggerConfig) -> None:
    logger = logging.getLogger()
    logger.handlers.clear()
    logger.setLevel(config.level)
    logger.addHandler(QueueHandler(queue))
    silence_third_party_loggers(config)
