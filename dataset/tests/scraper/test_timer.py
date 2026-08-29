from __future__ import annotations

from unittest.mock import patch

import pytest

from scraper.timer import timed


# =========
# `timed`
# =========
def test_timed_reports_the_elapsed_time_only_after_the_block_exits() -> None:
    with patch("scraper.timer.time.monotonic", side_effect=[100.0, 103.5]), timed() as timer:
        assert timer.elapsed == 0.0

    assert timer.elapsed == pytest.approx(3.5)


def test_timed_reports_the_elapsed_time_even_when_the_block_raises() -> None:
    with patch("scraper.timer.time.monotonic", side_effect=[10.0, 12.0]), pytest.raises(RuntimeError), timed() as timer:
        raise RuntimeError("scrape blew up")

    assert timer.elapsed == pytest.approx(2.0)
