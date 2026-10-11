from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from rendering.dataset.config import PipelineConfig, Range

CONFIG_FILE = Path(__file__).parents[3] / "rendering" / "dataset" / "config.toml"


# ===========
# `Range`
# ===========
@pytest.mark.parametrize("pair", [[1.0, 2.0], (1.0, 2.0)], ids=["list", "tuple"])
def test_range_is_created_from_a_pair(pair: list[float] | tuple[float, float]) -> None:
    created = Range.model_validate(pair)
    assert (created.low, created.high) == (1.0, 2.0)


@pytest.mark.parametrize("pair", [[1.0], [1.0, 2.0, 3.0]], ids=["too_short", "too_long"])
def test_range_rejects_anything_but_a_pair(pair: list[float]) -> None:
    with pytest.raises(ValidationError):
        Range.model_validate(pair)


def test_uniform_one_draws_inside_the_range() -> None:
    rng = np.random.default_rng(0)
    assert all(2.0 <= Range.model_validate([2.0, 3.0]).uniform_one(rng) <= 3.0 for _ in range(100))


def test_uniform_one_converts_the_boundaries_before_drawing() -> None:
    value = Range.model_validate([90.0, 90.0]).uniform_one(np.random.default_rng(0), convert=math.radians)
    assert value == pytest.approx(math.pi / 2)


def test_uniform_many_draws_the_requested_amount_inside_the_range() -> None:
    values = Range.model_validate([-1.0, 1.0]).uniform_many(np.random.default_rng(0), n=50)
    assert values.shape == (50,)
    assert ((-1.0 <= values) & (values <= 1.0)).all()


# =========================
# `PipelineConfig.load`
# =========================
def test_load_accepts_the_repository_config() -> None:
    cfg = PipelineConfig.load(CONFIG_FILE)
    assert cfg.camera_sampling.fov_range_deg.low <= cfg.camera_sampling.fov_range_deg.high
