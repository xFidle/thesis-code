from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import QhullError

from rendering.dataset.model import ModelOutline
from tests.rendering.dataset.conftest import OutlineFactory, PointsFactory


# ========================
# `ModelOutline.from_points`
# ========================
def test_from_points_keeps_every_given_point(cube: PointsFactory) -> None:
    points = cube()
    model = ModelOutline.from_points("1", points)
    assert model.outline.points == pytest.approx(points)


def test_from_points_raises_for_a_degenerate_point_cloud() -> None:
    coplanar = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)])
    with pytest.raises(QhullError):
        ModelOutline.from_points("1", coplanar)


# =================
# `ModelOutline.hull`
# =================
def test_hull_of_a_cube_is_its_eight_corners(outline: OutlineFactory) -> None:
    model = outline()
    assert len(model.hull) == 8
    assert sorted(model.hull.tolist()) == sorted(model.outline.points.tolist())


def test_hull_drops_points_enclosed_by_the_outline(cube: PointsFactory) -> None:
    interior = np.array([(0.0, 0.0, 0.0), (0.5, 0.25, -0.5)])
    model = ModelOutline.from_points("1", np.concatenate([cube(), interior]))
    assert len(model.outline.points) == 10
    assert len(model.hull) == 8


# ===================
# `ModelOutline.center`
# ===================
def test_center_of_a_symmetric_cloud_is_its_middle(outline: OutlineFactory) -> None:
    model = outline(low=0.0, high=2.0)
    assert model.center == pytest.approx((1.0, 1.0, 1.0))


def test_center_is_weighted_by_point_density_not_by_the_extremes(cube: PointsFactory) -> None:
    duplicated_corner = np.full((8, 3), -1.0)
    model = ModelOutline.from_points("1", np.concatenate([cube(), duplicated_corner]))
    assert model.center == pytest.approx((-0.5, -0.5, -0.5))


# ===================
# `ModelOutline.radius`
# ===================
def test_radius_spans_from_the_center_to_the_furthest_point(outline: OutlineFactory) -> None:
    model = outline()
    assert model.radius == pytest.approx(np.sqrt(3))


def test_radius_is_measured_from_the_density_weighted_center(cube: PointsFactory) -> None:
    duplicated_corner = np.full((8, 3), -1.0)
    model = ModelOutline.from_points("1", np.concatenate([cube(), duplicated_corner]))
    assert model.radius == pytest.approx(np.linalg.norm([1.5, 1.5, 1.5]))
