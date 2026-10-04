from __future__ import annotations

import json

import numpy as np
import pytest

from renderer.camera import BBox, Camera, CameraRandomizedParams, ScreenExtent
from tests.renderer.conftest import (
    NARROW_FOV,
    CameraFactory,
    OutlineFactory,
    ParamsFactory,
    PositionConfigFactory,
)

FULL_FRAME = ScreenExtent(x_min=-1.0, x_max=1.0, y_min=-1.0, y_max=1.0)


# ==================
# `ScreenExtent.of`
# ==================
def test_of_spans_the_extremes_of_each_axis() -> None:
    x, y = np.array([-0.5, 0.25, 0.75]), np.array([0.1, -0.9, 0.4])

    extent = ScreenExtent.of(x, y)

    assert (extent.x_min, extent.x_max) == pytest.approx((-0.5, 0.75))
    assert (extent.y_min, extent.y_max) == pytest.approx((-0.9, 0.4))


def test_of_a_single_point_is_degenerate() -> None:
    extent = ScreenExtent.of(np.array([0.3]), np.array([-0.7]))

    assert (extent.width, extent.height) == pytest.approx((0.0, 0.0))
    assert extent.middle == pytest.approx((0.3, -0.7))


def test_width_height_and_middle_describe_the_extent() -> None:
    extent = ScreenExtent(x_min=-0.5, x_max=0.5, y_min=0.2, y_max=0.8)

    assert extent.width == pytest.approx(1.0)
    assert extent.height == pytest.approx(0.6)
    assert extent.middle == pytest.approx((0.0, 0.5))


# ============================
# `BBox.from_screen_extent`
# ============================
def test_from_screen_extent_of_the_full_frame_covers_the_whole_image() -> None:
    bbox = BBox.from_screen_extent(FULL_FRAME)

    assert (bbox.x_center, bbox.y_center) == pytest.approx((0.5, 0.5))
    assert (bbox.width, bbox.height) == pytest.approx((1.0, 1.0))


def test_from_screen_extent_halves_the_normalized_size() -> None:
    extent = ScreenExtent(x_min=-0.5, x_max=0.5, y_min=-0.5, y_max=0.5)

    bbox = BBox.from_screen_extent(extent)

    assert (bbox.x_center, bbox.y_center) == pytest.approx((0.5, 0.5))
    assert (bbox.width, bbox.height) == pytest.approx((0.5, 0.5))


def test_from_screen_extent_flips_the_vertical_axis() -> None:
    upper_half = ScreenExtent(x_min=-1.0, x_max=1.0, y_min=0.5, y_max=1.0)

    bbox = BBox.from_screen_extent(upper_half)

    assert bbox.y_center == pytest.approx(0.125)
    assert bbox.height == pytest.approx(0.25)


def test_from_screen_extent_keeps_the_horizontal_axis(outline: OutlineFactory) -> None:
    left_quarter = ScreenExtent(x_min=-1.0, x_max=-0.5, y_min=-1.0, y_max=1.0)

    bbox = BBox.from_screen_extent(left_quarter)

    assert bbox.x_center == pytest.approx(0.125)
    assert bbox.width == pytest.approx(0.25)


def test_from_screen_extent_of_a_degenerate_extent_has_no_size() -> None:
    point = ScreenExtent(x_min=0.0, x_max=0.0, y_min=0.0, y_max=0.0)

    bbox = BBox.from_screen_extent(point)

    assert (bbox.width, bbox.height) == pytest.approx((0.0, 0.0))
    assert (bbox.x_center, bbox.y_center) == pytest.approx((0.5, 0.5))


@pytest.mark.parametrize(
    "extent",
    [
        ScreenExtent(x_min=-1.01, x_max=1.0, y_min=-1.0, y_max=1.0),
        ScreenExtent(x_min=-1.0, x_max=1.01, y_min=-1.0, y_max=1.0),
        ScreenExtent(x_min=-1.0, x_max=1.0, y_min=-1.01, y_max=1.0),
        ScreenExtent(x_min=-1.0, x_max=1.0, y_min=-1.0, y_max=1.01),
    ],
    ids=["left", "right", "bottom", "top"],
)
def test_from_screen_extent_rejects_a_model_reaching_outside_of_the_frame(extent: ScreenExtent) -> None:
    with pytest.raises(AssertionError):
        BBox.from_screen_extent(extent)


def test_from_screen_extent_accepts_a_model_touching_the_frame_border() -> None:
    assert BBox.from_screen_extent(FULL_FRAME).width == pytest.approx(1.0)


# ==================
# `BBox.manifest`
# ==================
def test_manifest_holds_the_four_yolo_coordinates() -> None:
    manifest = BBox.from_screen_extent(FULL_FRAME).manifest()

    assert manifest == {"x_center": 0.5, "y_center": 0.5, "width": 1.0, "height": 1.0}
    assert json.loads(json.dumps(manifest)) == manifest


def test_manifest_rounds_the_coordinates() -> None:
    extent = ScreenExtent(x_min=-1 / 3, x_max=1 / 3, y_min=-1 / 3, y_max=1 / 3)

    manifest = BBox.from_screen_extent(extent).manifest()

    assert manifest["width"] == 0.3333


# ==================================
# `CameraRandomizedParams.generate_uniformly`
# ==================================
@pytest.mark.parametrize("azimuth_bin", range(8), ids=[f"bin{i}" for i in range(8)])
def test_generate_uniformly_keeps_the_azimuth_inside_its_bin(
    azimuth_bin: int, position_config: PositionConfigFactory
) -> None:
    cfg = position_config(azimuths=8)
    bin_width = 2 * np.pi / cfg.azimuths

    params = CameraRandomizedParams.generate_uniformly(np.random.default_rng(azimuth_bin), cfg, azimuth_bin)

    assert azimuth_bin * bin_width <= params.azimuth < (azimuth_bin + 1) * bin_width


def test_generate_uniformly_draws_every_parameter_from_its_configured_range(
    position_config: PositionConfigFactory,
) -> None:
    cfg = position_config(
        offset_range=(-0.25, 0.25),
        fill_range=(0.6, 0.9),
        elevation_range_deg=(10.0, 60.0),
        roll_range_deg=(-15.0, 15.0),
    )

    params = CameraRandomizedParams.generate_uniformly(np.random.default_rng(42), cfg, azimuth_bin=0)

    assert np.radians(10.0) <= params.elevation <= np.radians(60.0)
    assert np.radians(-15.0) <= params.roll <= np.radians(15.0)
    assert 0.6 <= params.fill <= 0.9
    assert all(-0.25 <= offset <= 0.25 for offset in params.offset)


def test_generate_uniformly_is_reproducible_for_a_given_seed(position_config: PositionConfigFactory) -> None:
    cfg = position_config(fill_range=(0.6, 0.9))

    first = CameraRandomizedParams.generate_uniformly(np.random.default_rng(7), cfg, azimuth_bin=3)
    second = CameraRandomizedParams.generate_uniformly(np.random.default_rng(7), cfg, azimuth_bin=3)

    assert first == second


# ====================
# `Camera._direction`
# ====================
@pytest.mark.parametrize(
    ("azimuth", "elevation", "expected"),
    [
        (0.0, 0.0, (1.0, 0.0, 0.0)),
        (np.pi / 2, 0.0, (0.0, 1.0, 0.0)),
        (0.0, np.pi / 2, (0.0, 0.0, 1.0)),
    ],
    ids=["x_axis", "y_axis", "z_axis"],
)
def test_direction_points_along_the_sampled_angles(
    azimuth: float, elevation: float, expected: tuple[float, float, float], params: ParamsFactory
) -> None:
    direction = Camera._direction(params(azimuth=azimuth, elevation=elevation))

    assert direction == pytest.approx(expected)


def test_direction_is_a_unit_vector(params: ParamsFactory) -> None:
    direction = Camera._direction(params(azimuth=1.2, elevation=0.7))

    assert np.linalg.norm(direction) == pytest.approx(1.0)


# ===================
# `Camera._rotation`
# ===================
@pytest.mark.parametrize("elevation_deg", [10.0, 30.0, 60.0], ids=["low", "mid", "high"])
def test_rotation_is_a_right_handed_orthonormal_basis(elevation_deg: float, params: ParamsFactory) -> None:
    sampled = params(azimuth=0.9, elevation=np.radians(elevation_deg), roll=0.2)

    rotation = Camera._rotation(Camera._direction(sampled), sampled)

    assert rotation @ rotation.T == pytest.approx(np.eye(3))
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_rotation_spins_around_the_view_axis(params: ParamsFactory) -> None:
    unrolled = params(azimuth=0.9, elevation=0.4, roll=0.0)
    rolled = params(azimuth=0.9, elevation=0.4, roll=0.5)
    direction = Camera._direction(unrolled)

    assert Camera._rotation(direction, rolled)[:, 2] == pytest.approx(direction)
    assert Camera._rotation(direction, rolled)[:, 0] != pytest.approx(Camera._rotation(direction, unrolled)[:, 0])


# ==============================
# `Camera.to_screen_coordinates`
# ==============================
def test_to_screen_coordinates_places_the_viewed_point_in_the_middle(camera: CameraFactory) -> None:
    x, y = camera().to_screen_coordinates(np.zeros((1, 3)))

    assert (x[0], y[0]) == pytest.approx((0.0, 0.0))


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        ((0.0, 1.0, 0.0), (1.0, 0.0)),
        ((0.0, -1.0, 0.0), (-1.0, 0.0)),
        ((0.0, 0.0, 1.0), (0.0, 1.0)),
        ((0.0, 0.0, -1.0), (0.0, -1.0)),
    ],
    ids=["right", "left", "top", "bottom"],
)
def test_to_screen_coordinates_maps_the_frame_borders_to_the_unit_square(
    point: tuple[float, float, float], expected: tuple[float, float], camera: CameraFactory
) -> None:
    x, y = camera().to_screen_coordinates(np.array([point]))

    assert (x[0], y[0]) == pytest.approx(expected)


# ================
# `Camera.bbox`
# ================
def test_bbox_bounds_the_projected_points(camera: CameraFactory) -> None:
    points = np.array([(0.0, -0.5, -0.5), (0.0, 0.5, 0.5), (0.0, 0.0, 0.0)])

    bbox = camera().bbox(points)

    assert (bbox.x_center, bbox.y_center) == pytest.approx((0.5, 0.5))
    assert (bbox.width, bbox.height) == pytest.approx((0.5, 0.5))


def test_bbox_follows_the_model_upwards_in_the_image(camera: CameraFactory) -> None:
    raised = np.array([(0.0, -0.1, 0.4), (0.0, 0.1, 0.6)])

    bbox = camera().bbox(raised)

    assert bbox.y_center < 0.5


# =============================
# `Camera.sample` and `Camera._location`
# =============================
def test_sample_frames_the_model_to_the_requested_fill(
    camera: CameraFactory, outline: OutlineFactory, position_config: PositionConfigFactory
) -> None:
    cfg = position_config(fill_range=(0.8, 0.8))
    model = outline()

    sampled = Camera.sample(np.random.default_rng(0), cfg, model, (NARROW_FOV, NARROW_FOV), azimuth_bin=0)
    bbox = sampled.bbox(model.hull)

    assert max(bbox.width, bbox.height) == pytest.approx(0.8, abs=0.05)
    assert (bbox.x_center, bbox.y_center) == pytest.approx((0.5, 0.5), abs=0.05)


def test_sample_offsets_the_model_away_from_the_image_center(
    outline: OutlineFactory, position_config: PositionConfigFactory
) -> None:
    cfg = position_config(fill_range=(0.8, 0.8), offset_range=(0.25, 0.25))
    model = outline()

    sampled = Camera.sample(np.random.default_rng(0), cfg, model, (NARROW_FOV, NARROW_FOV), azimuth_bin=0)
    bbox = sampled.bbox(model.hull)

    assert bbox.x_center == pytest.approx(0.525, abs=0.02)
    assert bbox.y_center == pytest.approx(0.475, abs=0.02)


def test_sample_keeps_the_model_in_front_of_the_camera(
    outline: OutlineFactory, position_config: PositionConfigFactory
) -> None:
    cfg = position_config(elevation_range_deg=(10.0, 60.0), roll_range_deg=(-15.0, 15.0), fill_range=(0.6, 0.9))
    model = outline()

    for azimuth_bin in range(cfg.azimuths):
        sampled = Camera.sample(
            np.random.default_rng(azimuth_bin), cfg, model, (NARROW_FOV, NARROW_FOV), azimuth_bin=azimuth_bin
        )

        assert sampled.bbox(model.hull).width > 0


# ===============================
# `Camera.transformation_matrix`
# ===============================
def test_transformation_matrix_combines_the_pose(camera: CameraFactory) -> None:
    sampled = camera(location=(1.0, 2.0, 3.0))

    matrix = sampled.transformation_matrix

    assert matrix[:3, 3] == pytest.approx(sampled.location)
    assert matrix[:3, :3] == pytest.approx(sampled.rotation_matrix)
    assert matrix[3] == pytest.approx((0.0, 0.0, 0.0, 1.0))


# ==================
# `Camera.manifest`
# ==================
def test_manifest_is_json_serializable(camera: CameraFactory, params: ParamsFactory) -> None:
    sampled = camera(params_override=params(azimuth=np.pi, elevation=0.5, roll=-0.1, fill=0.75, offset=(0.1, -0.2)))

    manifest = sampled.manifest()

    assert json.loads(json.dumps(manifest)) == manifest
    assert manifest["azimuth_deg"] == pytest.approx(180.0)
    assert manifest["fill"] == pytest.approx(0.75)
    assert manifest["location"] == pytest.approx(sampled.location)
