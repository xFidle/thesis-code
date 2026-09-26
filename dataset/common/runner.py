from __future__ import annotations

import logging
import os
import sys
from collections.abc import Awaitable, Callable, Generator, Iterable, Sequence, Sized
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain
from multiprocessing import get_context
from typing import Any, cast

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from common.logger import redirect_root_logging, worker_log_listener
from common.timer import timed

logger = logging.getLogger(__name__)

# What a stage does to a single item. Returns whether the item came out suspicious, and raises
# one of the stage's own errors when it fails outright - the runner counts, it never inspects.
type Action[T] = Callable[[T], bool]
type AsyncAction[T] = Callable[[T], Awaitable[bool]]

UNFLAGGED = False


def _total(items: Iterable[Any]) -> int | None:
    return len(items) if isinstance(items, Sized) else None


@contextmanager
def _progress[T](items: Iterable[T], label: str, total: int | None, enabled: bool) -> Generator[Iterable[T]]:
    console = Console(stderr=True)
    if not enabled or not console.is_terminal:
        yield items
        return

    columns: list[ProgressColumn] = [
        TaskProgressColumn(),
        BarColumn(bar_width=None),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    ]
    separator = cast(ProgressColumn, (TextColumn("✦")))
    components = [x for x in chain.from_iterable([(col, separator) for col in columns])][:-1]
    progress = Progress(*components)
    # While live, rich swaps 'sys.stderr' for a proxy that prints above the bar; the root handler
    # captured the real stream at setup, so it has to be pointed at the proxy explicitly.
    with progress, redirect_root_logging(sys.stderr):
        yield progress.track(items, total=total, description=label)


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
    errors: list[type[Exception]],
    label: str,
    describe: Callable[[T], str] = str,
    use_progress: bool = False,
) -> int:
    """
    Drive 'action' over every item, keeping the stage-specific parts (what an item is, which errors are
    survivable) in the caller. Items are consumed lazily, so a generator whose state the action feeds
    back into stays valid.
    """
    results = StageResults()
    with timed() as timer, _progress(items, label, _total(items), use_progress) as iterable:
        for item in iterable:
            name = describe(item)
            try:
                with timed() as item_timer:
                    results.flagged += action(item)
                results.successes += 1
                logger.debug(f"Processed {name!r} in {item_timer.elapsed:.1f}s")

            except tuple(errors) as e:
                results.failures += 1
                logger.error(f"Could not process {name!r}: {e}")

        results.elapsed = timer.elapsed
        logger.info(f"{label} results: {results.summary}")
        return results.exit_code


async def run_stage_async[T](
    items: Iterable[T],
    action: AsyncAction[T],
    *,
    errors: list[type[Exception]],
    label: str,
    describe: Callable[[T], str] = str,
    use_progress: bool = False,
) -> int:
    """Same contract as 'run_stage', for stages whose per-item work is awaited."""
    results = StageResults()
    with timed() as timer, _progress(items, label, _total(items), use_progress) as iterable:
        for item in iterable:
            name = describe(item)
            try:
                with timed() as item_timer:
                    results.flagged += await action(item)
                results.successes += 1
                logger.debug(f"Processed {name!r} in {item_timer.elapsed:.1f}s")

            except tuple(errors) as e:
                results.failures += 1
                logger.error(f"Could not process {name!r}: {e}")

        results.elapsed = timer.elapsed
        logger.info(f"{label} results: {results.summary}")
        return results.exit_code


@dataclass(frozen=True)
class _Outcome:
    """What a worker sends home. Errors travel as text so an unpicklable exception cannot break the pool."""

    flagged: bool
    elapsed: float
    error: str | None = None


def _run_one[T](action: Action[T], item: T, errors: list[type[Exception]]) -> _Outcome:
    with timed() as item_timer:
        try:
            flagged = action(item)
        except tuple(errors) as e:
            return _Outcome(flagged=UNFLAGGED, elapsed=item_timer.elapsed, error=str(e))
    return _Outcome(flagged=flagged, elapsed=item_timer.elapsed)


def run_stage_parallel[T](
    items: Sequence[T],
    action: Action[T],
    *,
    errors: list[type[Exception]],
    label: str,
    jobs: int,
    describe: Callable[[T], str] = str,
    use_progress: bool = False,
    initializer: Callable[..., None] | None = None,
    initargs: tuple[Any, ...] = (),
    max_tasks_per_child: int | None = None,
) -> int:
    """
    Same contract as 'run_stage', spread over 'jobs' worker processes.

    Workers are spawned, not forked: a stage whose action drives an embedded interpreter (Blender's 'bpy')
    needs one interpreter per process, and forking one that is already initialised is not safe. The action
    and every item therefore have to be picklable, and items are consumed eagerly, so this cannot drive a
    generator whose state the action feeds back into - use 'run_stage' for that.
    """
    results = StageResults()
    context = get_context("spawn")
    log_queue = context.Queue()

    args: tuple[Any, ...] = (log_queue, *initargs)
    with (
        timed() as timer,
        worker_log_listener(log_queue),
        ProcessPoolExecutor(
            max_workers=jobs,
            mp_context=context,
            initializer=initializer,
            initargs=args,
            max_tasks_per_child=max_tasks_per_child,
        ) as pool,
    ):
        futures = {pool.submit(_run_one, action, item, errors): item for item in items}
        logger.info(f"{label} running {len(futures)} items over {jobs} workers")

        try:
            with _progress(as_completed(futures), label, len(futures), use_progress) as iterable:
                for future in iterable:
                    name = describe(futures[future])
                    outcome = future.result()
                    if outcome.error is not None:
                        results.failures += 1
                        logger.error(f"Could not process {name!r}: {outcome.error}")
                        continue

                    results.flagged += outcome.flagged
                    results.successes += 1
                    logger.debug(f"Processed {name!r} in {outcome.elapsed:.1f}s")

        except BrokenProcessPool as e:
            unfinished = [describe(item) for future, item in futures.items() if not future.done()]
            results.failures += len(unfinished)
            logger.error(f"Worker pool died ({e}), {len(unfinished)} items unprocessed: {unfinished}")

        results.elapsed = timer.elapsed
        logger.info(f"{label} results: {results.summary}")
        return results.exit_code


def default_jobs() -> int:
    return max(1, (os.process_cpu_count() or 1) // 2)
