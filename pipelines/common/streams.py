import logging
import os
import re
import sys
import threading
from collections.abc import Generator
from contextlib import contextmanager
from typing import Literal, TypeAlias

_FD: TypeAlias = Literal[1, 2]
_STREAMS = {
    1: sys.stdout,
    2: sys.stderr,
}


@contextmanager
def silence(fd: _FD = 1) -> Generator[None]:
    """Discard everything written to stdout or stderr at the file descriptor level, including output from C code."""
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
def capture_messages_from_stream(
    logger: logging.Logger, level: str = "DEBUG", regex: str | None = None, fd: _FD = 1
) -> Generator[None]:
    """Turn lines written to stdout or stderr, even from C code, into log records, dropping lines 'regex' misses."""

    def read() -> None:
        with open(r, "r", buffering=1) as descriptor:
            for line in descriptor:
                if regex is None:
                    message = line.strip()
                    if message:
                        logger.log(logging._nameToLevel[level], line.strip())  # pyright: ignore[reportPrivateUsage]
                    continue

                rexp = re.compile(regex)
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
