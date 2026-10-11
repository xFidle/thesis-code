from __future__ import annotations

import json

import numpy as np
import pytest

from rendering.dataset.camera import BBox, CameraRandomizedParams, PinholeCamera, ScreenExtent
from tests.rendering.dataset.conftest import (
    SQUARE,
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
    assert manifest["width"] == 0.33


# ==================================
# `CameraRandomizedParams.generate_uniformly`
# ==================================
@pytest.mark.parametrize("azimuth_bin", range(8), ids=[f"bin{i}" for i in range(8)])
def test_generate_uniformly_keeps_the_azimuth_inside_its_bin(
    azimuth_bin: int, position_config: PositionConfigFactory
) -> None:
    cfg = position_config(azimuths=8)
    bin_width = 2 * np.pi / cfg.azimuths
    params = CameraRandomizedParams.generate_uniformly(np.random.default_rng(azimuth_bin), cfg, azimuth_bin, SQUARE)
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
    params = CameraRandomizedParams.generate_uniformly(np.random.default_rng(42), cfg, 0, SQUARE)
    assert np.radians(10.0) <= params.elevation <= np.radians(60.0)
    assert np.radians(-15.0) <= params.roll <= np.radians(15.0)
    assert 0.6 <= params.fill <= 0.9
    assert all(-0.25 <= offset <= 0.25 for offset in params.offset)


def test_generate_uniformly_is_reproducible_for_a_given_seed(position_config: PositionConfigFactory) -> None:
    cfg = position_config(fill_range=(0.6, 0.9))
    first = CameraRandomizedParams.generate_uniformly(np.random.default_rng(7), cfg, 3, SQUARE)
    second = CameraRandomizedParams.generate_uniformly(np.random.default_rng(7), cfg, 3, SQUARE)
    assert first == second


def test_generate_uniformly_keeps_the_angles_in_degrees(position_config: PositionConfigFactory) -> None:
    cfg = position_config(fov_range_deg=(30.0, 70.0), elevation_range_deg=(10.0, 60.0))
    params = CameraRandomizedParams.generate_uniformly(np.random.default_rng(0), cfg, 0, SQUARE)
    assert 30.0 <= max(params.fov_deg) <= 70.0
    assert 10.0 <= params.elevation_deg <= 60.0


def test_radian_properties_convert_the_sampled_degrees(params: ParamsFactory) -> None:
    sampled = params(azimuth=np.pi, elevation=np.pi / 4, roll=-np.pi / 6, fov=(np.pi / 3, np.pi / 3))
    assert (sampled.azimuth_deg, sampled.elevation_deg, sampled.roll_deg) == pytest.approx((180.0, 45.0, -30.0))
    assert (sampled.azimuth, sampled.elevation, sampled.roll) == pytest.approx((np.pi, np.pi / 4, -np.pi / 6))
    assert sampled.fov == pytest.approx((np.pi / 3, np.pi / 3))


# ==============================================
# `CameraRandomizedParams._fov_from_longer_side`
# ==============================================
def test_fov_from_longer_side_of_a_square_image_is_equal_on_both_axes() -> None:
    assert CameraRandomizedParams._fov_from_longer_side(60.0, SQUARE) == pytest.approx((60.0, 60.0))


@pytest.mark.parametrize(("resolution", "long_axis"), [((640, 480), 0), ((480, 640), 1)], ids=["landscape", "portrait"])
def test_fov_from_longer_side_narrows_the_shorter_axis_by_the_aspect_ratio(
    resolution: tuple[int, int], long_axis: int
) -> None:
    fov = np.radians(CameraRandomizedParams._fov_from_longer_side(60.0, resolution))
    long, short = fov[long_axis], fov[1 - long_axis]
    assert long == pytest.approx(np.radians(60.0))
    assert np.tan(short / 2) / np.tan(long / 2) == pytest.approx(480 / 640)


def test_fov_longer_side_is_the_wider_angle(params: ParamsFactory) -> None:
    assert params(fov=(0.6, 0.8)).fov_longer_side == pytest.approx(0.8)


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
    direction = PinholeCamera._direction(params(azimuth=azimuth, elevation=elevation))
    assert direction == pytest.approx(expected)


def test_direction_is_a_unit_vector(params: ParamsFactory) -> None:
    direction = PinholeCamera._direction(params(azimuth=1.2, elevation=0.7))
    assert np.linalg.norm(direction) == pytest.approx(1.0)


# ===================
# `Camera._rotation`
# ===================
@pytest.mark.parametrize("elevation_deg", [10.0, 30.0, 60.0], ids=["low", "mid", "high"])
def test_rotation_is_a_right_handed_orthonormal_basis(elevation_deg: float, params: ParamsFactory) -> None:
    sampled = params(azimuth=0.9, elevation=np.radians(elevation_deg), roll=0.2)
    rotation = PinholeCamera._rotation(PinholeCamera._direction(sampled), sampled)
    assert rotation @ rotation.T == pytest.approx(np.eye(3))
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_rotation_spins_around_the_view_axis(params: ParamsFactory) -> None:
    unrolled = params(azimuth=0.9, elevation=0.4, roll=0.0)
    rolled = params(azimuth=0.9, elevation=0.4, roll=0.5)
    direction = PinholeCamera._direction(unrolled)
    assert PinholeCamera._rotation(direction, rolled)[:, 2] == pytest.approx(direction)
    assert PinholeCamera._rotation(direction, rolled)[:, 0] != pytest.approx(
        PinholeCamera._rotation(direction, unrolled)[:, 0]
    )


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


# =========================
# `Camera.heading_frame`
# =========================
@pytest.mark.parametrize("azimuth", [0.0, 0.9, np.pi, 4.0], ids=["x_axis", "diagonal", "opposite", "fourth_quadrant"])
def test_heading_frame_is_a_right_handed_orthonormal_basis(
    azimuth: float, camera: CameraFactory, params: ParamsFactory
) -> None:
    frame = camera(params_override=params(azimuth=azimuth, elevation=0.4)).heading_frame()
    assert frame @ frame.T == pytest.approx(np.eye(2))
    assert np.linalg.det(frame) == pytest.approx(1.0)


def test_heading_frame_points_where_the_camera_looks(camera: CameraFactory) -> None:
    e_u, e_v = camera().heading_frame()
    assert e_v == pytest.approx((-1.0, 0.0))
    assert e_u == pytest.approx((0.0, 1.0))


def test_heading_frame_u_axis_matches_the_camera_right_without_roll(
    camera: CameraFactory, params: ParamsFactory
) -> None:
    sampled = camera(params_override=params(azimuth=0.9, elevation=0.4))
    e_u, _ = sampled.heading_frame()
    assert e_u == pytest.approx(sampled.rotation_matrix[:2, 0])


@pytest.mark.parametrize(("other_elevation", "other_roll"), [(1.0, 0.0), (0.4, 0.3)], ids=["elevation", "roll"])
def test_heading_frame_ignores_pitch_and_roll(
    other_elevation: float, other_roll: float, camera: CameraFactory, params: ParamsFactory
) -> None:
    reference = camera(params_override=params(azimuth=0.9, elevation=0.4)).heading_frame()
    other = camera(params_override=params(azimuth=0.9, elevation=other_elevation, roll=other_roll)).heading_frame()
    assert other == pytest.approx(reference)


# =========================================
# `Camera.corner_rays_plane_intersection`
# =========================================
FLOOR_NORMAL, ORIGIN = np.array((0.0, 0.0, 1.0)), np.zeros(3)


def test_corner_rays_plane_intersection_hits_the_frame_corners_on_the_viewed_plane(camera: CameraFactory) -> None:
    hits = camera().corner_rays_plane_intersection(np.array((1.0, 0.0, 0.0)), ORIGIN)
    expected = [(0.0, -1.0, -1.0), (0.0, -1.0, 1.0), (0.0, 1.0, 1.0), (0.0, 1.0, -1.0)]
    assert hits == pytest.approx(np.array(expected))


@pytest.mark.parametrize("roll", [0.0, 0.25], ids=["level", "rolled"])
def test_corner_rays_plane_intersection_lands_on_the_floor_at_the_screen_corners(
    roll: float, camera: CameraFactory, params: ParamsFactory
) -> None:
    sampled = camera(location=(3.0, 1.0, 4.0), params_override=params(azimuth=0.3, elevation=np.radians(60), roll=roll))
    hits = sampled.corner_rays_plane_intersection(FLOOR_NORMAL, ORIGIN)
    assert hits[:, 2] == pytest.approx(np.zeros(4))
    x, y = sampled.to_screen_coordinates(hits)
    assert np.column_stack((x, y)) == pytest.approx(np.array([(-1, -1), (-1, 1), (1, 1), (1, -1)]))


def test_corner_rays_plane_intersection_misses_a_plane_behind_the_camera(camera: CameraFactory) -> None:
    behind = np.array((10.0, 0.0, 0.0))
    hits = camera().corner_rays_plane_intersection(np.array((1.0, 0.0, 0.0)), behind)
    assert np.isnan(hits).all()


def test_corner_rays_plane_intersection_misses_the_floor_above_the_horizon(camera: CameraFactory) -> None:
    hits = camera(location=(5.0, 0.0, 2.0)).corner_rays_plane_intersection(FLOOR_NORMAL, ORIGIN)
    bottom, top = hits[[0, 3]], hits[[1, 2]]
    assert not np.isnan(bottom).any()
    assert np.isnan(top).all()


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
    sampled = PinholeCamera.sample(np.random.default_rng(0), cfg, model, 0, SQUARE)
    bbox = sampled.bbox(model.hull)
    assert max(bbox.width, bbox.height) == pytest.approx(0.8, abs=0.05)
    assert (bbox.x_center, bbox.y_center) == pytest.approx((0.5, 0.5), abs=0.05)


def test_sample_offsets_the_model_away_from_the_image_center(
    outline: OutlineFactory, position_config: PositionConfigFactory
) -> None:
    cfg = position_config(fill_range=(0.8, 0.8), offset_range=(0.25, 0.25))
    model = outline()
    sampled = PinholeCamera.sample(np.random.default_rng(0), cfg, model, 0, SQUARE)
    bbox = sampled.bbox(model.hull)
    assert bbox.x_center == pytest.approx(0.525, abs=0.02)
    assert bbox.y_center == pytest.approx(0.475, abs=0.02)


def test_sample_keeps_the_model_in_front_of_the_camera(
    outline: OutlineFactory, position_config: PositionConfigFactory
) -> None:
    cfg = position_config(elevation_range_deg=(10.0, 60.0), roll_range_deg=(-15.0, 15.0), fill_range=(0.6, 0.9))
    model = outline()
    for azimuth_bin in range(cfg.azimuths):
        sampled = PinholeCamera.sample(np.random.default_rng(azimuth_bin), cfg, model, azimuth_bin, SQUARE)
        assert sampled.bbox(model.hull).width > 0


# ========================
# `Camera.focus_target`
# ========================
def test_focus_target_lies_a_third_into_the_model_depth(camera: CameraFactory, outline: OutlineFactory) -> None:
    target = camera().focus_target(outline().hull)
    assert target == pytest.approx((1 / 3, 0.0, 0.0))


def test_focus_target_lies_on_the_view_axis_in_front_of_the_camera(
    camera: CameraFactory, outline: OutlineFactory, params: ParamsFactory
) -> None:
    sampled = camera(location=(3.0, 1.0, 4.0), params_override=params(azimuth=0.3, elevation=np.radians(60), roll=0.2))
    target = sampled.focus_target(outline().hull)
    x, y = sampled.to_screen_coordinates(target[None])
    assert (x[0], y[0]) == pytest.approx((0.0, 0.0))
    assert (target - sampled.location) @ -sampled.rotation_matrix[:, 2] > 0


# ===============================
# `Camera.transformation_matrix`
# ===============================
def test_transformation_matrix_combines_the_pose(camera: CameraFactory) -> None:
    sampled = camera(location=(1.0, 2.0, 3.0))
    matrix = sampled.transformation_matrix
    assert matrix[:3, 3] == pytest.approx(sampled.location)
    assert matrix[:3, :3] == pytest.approx(sampled.rotation_matrix)
    assert matrix[3] == pytest.approx((0.0, 0.0, 0.0, 1.0))
