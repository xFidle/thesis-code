from __future__ import annotations

import sys
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from itertools import chain
from typing import cast

from rich.console import Console, RenderableType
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

from common.logger import redirect_root_logging


class StageProgress(Progress):
    """
    One live 'rich' display per stage. Stage bar is at the bottom, while the bars
    opened during runtime are stacked above the opened bars are stacked above.
    """

    def get_renderables(self) -> Iterable[RenderableType]:
        tasks = self.tasks
        yield self.make_tasks_table([*tasks[1:], *tasks[:1]])

    def item(self, label: str, total: int | None, completed: int = 0) -> Callable[[], None]:
        task = self.add_task(label, total=total, completed=completed)
        return lambda: self.advance(task)

    @contextmanager
    def subtask(self, label: str, total: int | None, completed: int = 0) -> Generator[Callable[[], None]]:
        task = self.add_task(label, total=total, completed=completed)
        try:
            yield lambda: self.advance(task)
        finally:
            self.remove_task(task)


@contextmanager
def rich_progress_bar() -> Generator[StageProgress | None]:
    """Build one progress bar that should be passed down to callers that want render child bar."""
    console = Console(stderr=True)
    if not console.is_terminal:
        yield None
        return

    columns: list[ProgressColumn] = [
        TextColumn("[blue]{task.description}"),
        TaskProgressColumn(),
        BarColumn(bar_width=None),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    ]

    separator = cast(ProgressColumn, (TextColumn("✦")))
    components = [x for x in chain.from_iterable([(col, separator) for col in columns])][:-1]
    progress = StageProgress(*components, console=console, redirect_stdout=False)
    with progress, redirect_root_logging(sys.stderr):
        yield progress
