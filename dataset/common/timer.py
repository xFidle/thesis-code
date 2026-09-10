import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class Timer:
    """Holds the wall-clock seconds a 'timed' block took. Only meaningful once the block has exited."""

    elapsed: float = 0.0


@contextmanager
def timed() -> Generator[Timer]:
    timer = Timer()
    start = time.monotonic()
    try:
        yield timer
    finally:
        timer.elapsed = time.monotonic() - start
