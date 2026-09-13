from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest

from common.runner import StageResults, run_stage, run_stage_async


class Boom(Exception):
    pass


class Unexpected(Exception):
    pass


def _action(item: str) -> bool:
    match item:
        case "boom":
            raise Boom("survivable")
        case "unexpected":
            raise Unexpected("not in the caught tuple")
        case "flagged":
            return True
        case _:
            return False


async def _async_action(item: str) -> bool:
    return _action(item)


# ==============
# `StageResults`
# ==============
def test_stage_results_exit_code_reports_failure_only_when_something_failed() -> None:
    assert StageResults(successes=3, flagged=2).exit_code == 0
    assert StageResults(successes=3, failures=1).exit_code == 1


def test_stage_results_summary_lists_every_counter() -> None:
    results = StageResults(successes=2, failures=1, flagged=1, elapsed=3.25)
    assert results.summary == "successes=2 failures=1 flagged=1 in=3.2s"


# ============
# `run_stage`
# ============
def test_run_stage_returns_zero_when_every_item_succeeds() -> None:
    assert run_stage(["a", "b"], _action, errors=(Boom,), label="Test") == 0


def test_run_stage_counts_a_listed_error_and_keeps_going() -> None:
    processed: list[str] = []

    def action(item: str) -> bool:
        processed.append(item)
        return _action(item)

    assert run_stage(["a", "boom", "b"], action, errors=(Boom,), label="Test") == 1
    assert processed == ["a", "boom", "b"]


def test_run_stage_lets_an_unlisted_error_propagate() -> None:
    with pytest.raises(Unexpected):
        run_stage(["unexpected"], _action, errors=(Boom,), label="Test")


def test_run_stage_flagged_items_do_not_fail_the_run() -> None:
    assert run_stage(["flagged", "flagged"], _action, errors=(Boom,), label="Test") == 0


def test_run_stage_accepts_no_items() -> None:
    assert run_stage([], _action, errors=(Boom,), label="Test") == 0


def test_run_stage_consumes_items_lazily_so_the_action_can_feed_them() -> None:
    seen: list[int] = []

    def items() -> Iterator[int]:
        for i in range(3):
            seen.append(i)
            yield i

    def action(item: int) -> bool:
        # An item is only produced once the previous one has been acted on
        assert seen == list(range(item + 1))
        return False

    assert run_stage(items(), action, errors=(Boom,), label="Test") == 0
    assert seen == [0, 1, 2]


def test_run_stage_reports_items_through_describe(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("ERROR"):
        run_stage(["boom"], _action, errors=(Boom,), label="Test", describe=lambda item: item.upper())

    assert "'BOOM'" in caplog.text


# ==================
# `run_stage_async`
# ==================
def test_run_stage_async_returns_zero_when_every_item_succeeds() -> None:
    assert asyncio.run(run_stage_async(["a", "b"], _async_action, errors=(Boom,), label="Test")) == 0


def test_run_stage_async_counts_a_listed_error_and_keeps_going() -> None:
    assert asyncio.run(run_stage_async(["a", "boom"], _async_action, errors=(Boom,), label="Test")) == 1


def test_run_stage_async_lets_an_unlisted_error_propagate() -> None:
    with pytest.raises(Unexpected):
        asyncio.run(run_stage_async(["unexpected"], _async_action, errors=(Boom,), label="Test"))


def test_run_stage_async_flagged_items_do_not_fail_the_run() -> None:
    assert asyncio.run(run_stage_async(["flagged"], _async_action, errors=(Boom,), label="Test")) == 0
