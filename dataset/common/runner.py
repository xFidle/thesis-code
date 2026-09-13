from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass

from common.timer import timed

logger = logging.getLogger(__name__)

# What a stage does to a single item. Returns whether the item came out suspicious, and raises
# one of the stage's own errors when it fails outright - the runner counts, it never inspects.
type Action[T] = Callable[[T], bool]
type AsyncAction[T] = Callable[[T], Awaitable[bool]]

UNFLAGGED = False


@dataclass
class StageResults:
    """Tally of one stage run. 'flagged' items succeeded, they just came out worth a second look."""

    successes: int = 0
    failures: int = 0
    flagged: int = 0
    elapsed: float = 0.0

    @property
    def summary(self) -> str:
        fields = {
            "successes": self.successes,
            "failures": self.failures,
            "flagged": self.flagged,
            "in": f"{self.elapsed:.1f}s",
        }
        return " ".join(f"{key}={value}" for key, value in fields.items())

    @property
    def exit_code(self) -> int:
        return 1 if self.failures > 0 else 0


def run_stage[T](
    items: Iterable[T],
    action: Action[T],
    *,
    errors: tuple[type[Exception], ...],
    label: str,
    describe: Callable[[T], str] = str,
) -> int:
    """
    Drive 'action' over every item, keeping the stage-specific parts (what an item is, which errors are
    survivable) in the caller. Items are consumed lazily, so a generator whose state the action feeds
    back into stays valid.
    """
    results = StageResults()
    with timed() as timer:
        for item in items:
            name = describe(item)
            try:
                with timed() as item_timer:
                    results.flagged += action(item)
                results.successes += 1
                logger.debug(f"Processed {name!r} in {item_timer.elapsed:.1f}s")

            except errors as e:
                results.failures += 1
                logger.error(f"Could not process {name!r}: {e}")

    results.elapsed = timer.elapsed
    logger.info(f"{label} results: {results.summary}")
    return results.exit_code


async def run_stage_async[T](
    items: Iterable[T],
    action: AsyncAction[T],
    *,
    errors: tuple[type[Exception], ...],
    label: str,
    describe: Callable[[T], str] = str,
) -> int:
    """Same contract as 'run_stage', for stages whose per-item work is awaited."""
    results = StageResults()
    with timed() as timer:
        for item in items:
            name = describe(item)
            try:
                with timed() as item_timer:
                    results.flagged += await action(item)
                results.successes += 1
                logger.debug(f"Processed {name!r} in {item_timer.elapsed:.1f}s")

            except errors as e:
                results.failures += 1
                logger.error(f"Could not process {name!r}: {e}")

    results.elapsed = timer.elapsed
    logger.info(f"{label} results: {results.summary}")
    return results.exit_code
