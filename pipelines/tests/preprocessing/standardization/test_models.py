from __future__ import annotations

import math
from itertools import permutations

import numpy as np
import numpy.typing as npt
import pytest

from preprocessing.standardization.models import BoundingBox, LEGOModel, LEGOPart, Vec3
from tests.preprocessing.standardization.conftest import BoxFactory, BrickFactory, Corner, PartFactory


def _partition(submodels: set[LEGOModel]) -> set[frozenset[str]]:
    return {frozenset(m.blender_parts) for m in submodels}


def _xyz(vertex: Vec3) -> tuple[float, ...]:
    return tuple(vertex.tolist())


def _cube_corners(low: float, high: float) -> npt.NDArray[np.float64]:
    return np.array([(x, y, z) for x in (low, high) for y in (low, high) for z in (low, high)], dtype=np.float64)


def _translation(x: float, y: float, z: float) -> npt.NDArray[np.float64]:
    matrix = np.eye(4)
    matrix[:3, 3] = (x, y, z)
    return matrix


def _rotation_z(angle: float) -> npt.NDArray[np.float64]:
    c, s = math.cos(angle), math.sin(angle)
    matrix = np.eye(4)
    matrix[:2, :2] = ((c, -s), (s, c))
    return matrix


# ==========================
# `BoundingBox.from_corners`
# ==========================
def test_from_corners_spans_the_extremes_of_the_transformed_corners() -> None:
    bbox = BoundingBox.from_corners(_cube_corners(0, 1), np.eye(4))
    assert _xyz(bbox.min_vertex) == pytest.approx((0, 0, 0))
    assert _xyz(bbox.max_vertex) == pytest.approx((1, 1, 1))
    assert _xyz(bbox.center) == pytest.approx((0.5, 0.5, 0.5))


@pytest.mark.parametrize(
    ("world_matrix", "expected_min", "expected_max"),
    [
        (_translation(10, 20, 30), (10, 20, 30), (11, 21, 31)),
        (np.diag((3.0, 3.0, 3.0, 1.0)), (0, 0, 0), (3, 3, 3)),
    ],
    ids=["translated", "scaled"],
)
def test_from_corners_applies_the_world_matrix(
    world_matrix: npt.NDArray[np.float64], expected_min: Corner, expected_max: Corner
) -> None:
    bbox = BoundingBox.from_corners(_cube_corners(0, 1), world_matrix)
    assert _xyz(bbox.min_vertex) == pytest.approx(expected_min)
    assert _xyz(bbox.max_vertex) == pytest.approx(expected_max)


def test_from_corners_of_a_rotated_box_is_the_enclosing_axis_aligned_box() -> None:
    half_diagonal = math.sqrt(2) / 2
    bbox = BoundingBox.from_corners(_cube_corners(-0.5, 0.5), _rotation_z(math.radians(45)))
    # The box around a rotated part is looser than the part: x/y grow, z is untouched.
    assert _xyz(bbox.min_vertex) == pytest.approx((-half_diagonal, -half_diagonal, -0.5))
    assert _xyz(bbox.max_vertex) == pytest.approx((half_diagonal, half_diagonal, 0.5))
    assert _xyz(bbox.center) == pytest.approx((0, 0, 0))


def test_from_corners_of_a_single_corner_is_degenerate() -> None:
    bbox = BoundingBox.from_corners([(1, 2, 3)], np.eye(4))
    assert np.array_equal(bbox.min_vertex, bbox.max_vertex)
    assert np.array_equal(bbox.center, bbox.min_vertex)
    assert bbox.longest_dim == 0


def test_from_corners_of_no_corners_is_an_error() -> None:
    with pytest.raises(ValueError):
        _ = BoundingBox.from_corners([], np.eye(4))


# =============================
# `BoundingBox.from_many_boxes`
# =============================
def test_union_of_one_box_is_that_box(box: BoxFactory) -> None:
    only = box((1, 2, 3), (4, 5, 6))
    assert BoundingBox.from_many_boxes([only]) == only


def test_union_spans_every_box(box: BoxFactory) -> None:
    boxes = [box((0, 0, 0), (1, 1, 1)), box((-5, 2, 0), (-4, 3, 1)), box((0, 0, 8), (1, 1, 9))]
    union = BoundingBox.from_many_boxes(boxes)
    assert (_xyz(union.min_vertex), _xyz(union.max_vertex)) == ((-5, 0, 0), (1, 3, 9))


def test_union_with_a_contained_box_is_the_container(box: BoxFactory) -> None:
    container = box((0, 0, 0), (10, 10, 10))
    assert BoundingBox.from_many_boxes([container, box((1, 1, 1), (2, 2, 2))]) == container


def test_union_recenters_on_the_spanning_box_not_on_the_input_centers(box: BoxFactory) -> None:
    big = box((0, 0, 0), (10, 10, 10))
    small = box((100, 0, 0), (101, 1, 1))
    union = BoundingBox.from_many_boxes([big, small])
    assert _xyz(union.center) == pytest.approx((50.5, 5, 5))
    assert not np.allclose(union.center, (big.center + small.center) / 2)


def test_union_of_no_boxes_is_an_error() -> None:
    with pytest.raises(ValueError):
        _ = BoundingBox.from_many_boxes([])


# ===========================
# `BoundingBox.longest_dim`
# ===========================
@pytest.mark.parametrize(
    ("min_corner", "max_corner", "expected"),
    [
        ((0, 0, 0), (7, 2, 3), 7),
        ((0, 0, 0), (2, 7, 3), 7),
        ((0, 0, 0), (2, 3, 7), 7),
        ((0, 0, 0), (4, 4, 4), 4),
        ((1, 1, 1), (1, 1, 1), 0),
    ],
    ids=["x", "y", "z", "cube", "degenerate"],
)
def test_longest_dim_is_the_largest_extent(
    min_corner: Corner, max_corner: Corner, expected: float, box: BoxFactory
) -> None:
    assert box(min_corner, max_corner).longest_dim == expected


# =====================
# `BoundingBox.__and__`
# =====================
def test_intersection_of_overlapping_boxes_is_the_shared_region(box: BoxFactory) -> None:
    assert box((0, 0, 0), (2, 2, 2)) & box((1, 1, 1), (3, 3, 3)) == box((1, 1, 1), (2, 2, 2))


def test_intersection_with_a_contained_box_is_the_contained_box(box: BoxFactory) -> None:
    inner = box((1, 1, 1), (2, 2, 2))
    assert box((0, 0, 0), (10, 10, 10)) & inner == inner


def test_intersection_with_itself_is_itself(box: BoxFactory) -> None:
    b = box((0, 0, 0), (2, 3, 4))
    assert b & b == b


def test_boxes_that_touch_on_a_face_intersect_in_a_flat_box(box: BoxFactory) -> None:
    contact = box((0, 0, 0), (1, 1, 1)) & box((1, 0, 0), (2, 1, 1))
    assert contact is not None
    assert (_xyz(contact.min_vertex), _xyz(contact.max_vertex)) == ((1, 0, 0), (1, 1, 1))


@pytest.mark.parametrize(
    ("min_corner", "max_corner", "expected_min", "expected_max"),
    [
        ((1, 1, 0), (2, 2, 1), (1, 1, 0), (1, 1, 1)),
        ((1, 1, 1), (2, 2, 2), (1, 1, 1), (1, 1, 1)),
    ],
    ids=["edge", "corner"],
)
def test_boxes_that_touch_on_an_edge_or_corner_intersect(
    min_corner: Corner, max_corner: Corner, expected_min: Corner, expected_max: Corner, box: BoxFactory
) -> None:
    contact = box((0, 0, 0), (1, 1, 1)) & box(min_corner, max_corner)
    assert contact is not None
    assert (_xyz(contact.min_vertex), _xyz(contact.max_vertex)) == (expected_min, expected_max)


@pytest.mark.parametrize(
    ("min_corner", "max_corner"),
    [
        ((2, 0, 0), (3, 1, 1)),
        ((0, 2, 0), (1, 3, 1)),
        ((0, 0, 2), (1, 1, 3)),
    ],
    ids=["x", "y", "z"],
)
def test_disjoint_boxes_do_not_intersect(min_corner: Corner, max_corner: Corner, box: BoxFactory) -> None:
    assert box((0, 0, 0), (1, 1, 1)) & box(min_corner, max_corner) is None


@pytest.mark.parametrize(
    ("min_corner", "max_corner"),
    [((1, 1, 1), (3, 3, 3)), ((5, 5, 5), (6, 6, 6))],
    ids=["overlapping", "disjoint"],
)
def test_intersection_is_symmetric(min_corner: Corner, max_corner: Corner, box: BoxFactory) -> None:
    left = box((0, 0, 0), (2, 2, 2))
    right = box(min_corner, max_corner)
    assert left & right == right & left


# ============
# `LEGOModel`
# ============
def test_model_bbox_spans_all_parts(part: PartFactory) -> None:
    model = LEGOModel([part("a", (0, 0, 0), (1, 1, 1)), part("b", (-3, 0, 4), (-2, 1, 5))])
    assert (_xyz(model.bbox.min_vertex), _xyz(model.bbox.max_vertex)) == ((-3, 0, 0), (1, 1, 5))


def test_anchor_sits_at_the_horizontal_center_of_the_base(part: PartFactory) -> None:
    model = LEGOModel([part("a", (0, 0, 2), (4, 6, 8))])
    assert _xyz(model.anchor_location) == pytest.approx((2, 3, 2))


def test_center_translation_moves_the_anchor_to_the_origin(part: PartFactory) -> None:
    model = LEGOModel([part("a", (10, -4, 2), (14, 2, 8))])
    assert _xyz(model.anchor_location + model.center_translation) == pytest.approx((0, 0, 0))


def test_blender_parts_lists_part_names_in_order(brick: BrickFactory) -> None:
    model = LEGOModel([brick("hull"), brick("wing", x=10), brick("tail", x=20)])
    assert model.blender_parts == ["hull", "wing", "tail"]


def test_model_without_parts_is_an_error() -> None:
    with pytest.raises(ValueError):
        _ = LEGOModel([])


# ====================
# `LEGOModel.cluster`
# ====================
def test_single_part_clusters_into_one_submodel(brick: BrickFactory) -> None:
    assert _partition(LEGOModel([brick("only")]).cluster()) == {frozenset({"only"})}


def test_overlapping_parts_cluster_together(brick: BrickFactory) -> None:
    model = LEGOModel([brick("a"), brick("b", x=0.5)])
    assert _partition(model.cluster()) == {frozenset({"a", "b"})}


def test_disjoint_parts_cluster_apart(brick: BrickFactory) -> None:
    model = LEGOModel([brick("a"), brick("b", x=5)])
    assert _partition(model.cluster()) == {frozenset({"a"}), frozenset({"b"})}


def test_parts_touching_on_a_face_cluster_together(brick: BrickFactory) -> None:
    model = LEGOModel([brick("a"), brick("b", x=1)])
    assert _partition(model.cluster()) == {frozenset({"a", "b"})}


def test_clustering_is_transitive_along_a_chain(brick: BrickFactory) -> None:
    left, middle, right = brick("left"), brick("middle", x=1), brick("right", x=2)
    assert (left.bbox & right.bbox) is None
    assert _partition(LEGOModel([left, middle, right]).cluster()) == {frozenset({"left", "middle", "right"})}


def test_separate_groups_stay_separate(brick: BrickFactory) -> None:
    front = [brick("f0"), brick("f1", x=1), brick("f2", x=2)]
    back = [brick("b0", y=50), brick("b1", x=1, y=50), brick("b2", x=2, y=50)]
    assert _partition(LEGOModel(front + back).cluster()) == {
        frozenset({"f0", "f1", "f2"}),
        frozenset({"b0", "b1", "b2"}),
    }


def test_a_hub_touching_many_mutually_disjoint_parts_is_one_cluster(part: PartFactory, brick: BrickFactory) -> None:
    hub = part("hub", (0, 0, 0), (10, 10, 1))
    spokes = [brick(f"spoke{i}", x=2 * i, z=1) for i in range(4)]
    assert all((a.bbox & b.bbox) is None for a, b in permutations(spokes, 2))
    clusters = LEGOModel([hub, *spokes]).cluster()
    assert _partition(clusters) == {frozenset({"hub", "spoke0", "spoke1", "spoke2", "spoke3"})}


def test_cluster_partitions_every_part_exactly_once(brick: BrickFactory) -> None:
    model = LEGOModel([brick("a"), brick("b", x=1), brick("c", x=9), brick("d", x=20), brick("e", x=21)])
    clustered = [name for submodel in model.cluster() for name in submodel.blender_parts]
    assert sorted(clustered) == sorted(model.blender_parts)


def test_cluster_does_not_depend_on_part_order(brick: BrickFactory) -> None:
    parts = [brick("a"), brick("b", x=1), brick("c", x=9), brick("d", x=10)]
    expected = {frozenset({"a", "b"}), frozenset({"c", "d"})}
    for ordering in permutations(parts):
        assert _partition(LEGOModel(list(ordering)).cluster()) == expected


def test_submodel_bbox_spans_only_its_own_parts(part: PartFactory) -> None:
    model = LEGOModel(
        [
            part("a", (0, 0, 0), (1, 1, 1)),
            part("b", (1, 0, 0), (2, 1, 1)),
            part("far", (100, 0, 0), (101, 1, 1)),
        ]
    )
    biggest = max(model.cluster(), key=lambda m: len(m.parts))
    assert (_xyz(biggest.bbox.min_vertex), _xyz(biggest.bbox.max_vertex)) == ((0, 0, 0), (2, 1, 1))
    assert biggest.bbox.longest_dim == 2


def test_parts_within_the_margin_cluster_together(brick: BrickFactory) -> None:
    model = LEGOModel([brick("a"), brick("b", x=1.05)])
    assert _partition(model.cluster()) == {frozenset({"a"}), frozenset({"b"})}
    assert _partition(model.cluster(margin_ratio=0.1)) == {frozenset({"a", "b"})}


def test_parts_beyond_the_margin_cluster_apart(brick: BrickFactory) -> None:
    model = LEGOModel([brick("a"), brick("b", x=1.5)])
    assert _partition(model.cluster(margin_ratio=0.1)) == {frozenset({"a"}), frozenset({"b"})}


def test_margin_scales_with_the_typical_part_size(brick: BrickFactory) -> None:
    model = LEGOModel([brick("a", size=10), brick("b", x=10.5, size=10)])
    assert _partition(model.cluster(margin_ratio=0.1)) == {frozenset({"a", "b"})}


def test_margin_does_not_join_parts_whose_meshes_stay_apart(brick: BrickFactory) -> None:
    model = LEGOModel([brick("a", detached={"b"}), brick("b", x=1.05)])
    assert _partition(model.cluster(margin_ratio=0.1)) == {frozenset({"a"}), frozenset({"b"})}


# ===================
# `LEGOModel.divide`
# ===================
def _kept(submodels: set[LEGOModel]) -> set[str]:
    return {name for m in submodels for name in m.blender_parts}


# Submodels under this many parts are never kept, so the tests build rows at least this long
_MIN_PARTS = 15


def _row(brick: BrickFactory, prefix: str, count: int, y: float = 0, step: float = 1) -> list[LEGOPart]:
    """A chain of touching bricks along x - one submodel - far enough apart in y from other rows."""
    return [brick(f"{prefix}{i}", x=i * step, y=y) for i in range(count)]


def _names(prefix: str, count: int) -> set[str]:
    return {f"{prefix}{i}" for i in range(count)}


def test_divide_keeps_the_largest_submodel(brick: BrickFactory) -> None:
    model = LEGOModel(_row(brick, "main", _MIN_PARTS) + [brick("loose", y=50)])
    to_keep, to_remove = model.divide()
    assert _kept(to_keep) == _names("main", _MIN_PARTS)
    assert _partition(to_remove) == {frozenset({"loose"})}


def test_divide_removes_every_other_submodel(brick: BrickFactory) -> None:
    model = LEGOModel(_row(brick, "main", _MIN_PARTS) + [brick("loose1", y=50), brick("loose2", y=100)])
    to_keep, to_remove = model.divide()
    assert len(to_remove) == 2
    assert _partition(to_remove | to_keep) == _partition(model.cluster())


def test_divide_of_a_connected_model_removes_nothing(brick: BrickFactory) -> None:
    model = LEGOModel(_row(brick, "main", _MIN_PARTS))
    to_keep, to_remove = model.divide()
    assert (_kept(to_keep), to_remove) == (_names("main", _MIN_PARTS), set())


def test_divide_keeps_tied_largest_submodels(brick: BrickFactory) -> None:
    model = LEGOModel(_row(brick, "a", _MIN_PARTS) + _row(brick, "b", _MIN_PARTS, y=50))
    to_keep, to_remove = model.divide()
    assert _partition(to_keep) == {frozenset(_names("a", _MIN_PARTS)), frozenset(_names("b", _MIN_PARTS))}
    assert to_remove == set()


def test_divide_keeps_comparable_submodels(brick: BrickFactory) -> None:
    model = LEGOModel(_row(brick, "big", 40) + _row(brick, "mid", 25, y=50) + _row(brick, "small", 15, y=100))
    to_keep, to_remove = model.divide(keep_ratio=0.5)
    assert _kept(to_keep) == _names("big", 40) | _names("mid", 25)
    assert _kept(to_remove) == _names("small", 15)


def test_divide_with_full_keep_ratio_keeps_only_the_largest(brick: BrickFactory) -> None:
    model = LEGOModel(_row(brick, "big", 30) + _row(brick, "mid", 20, y=50))
    to_keep, _ = model.divide(keep_ratio=1.0)
    assert _kept(to_keep) == _names("big", 30)


def test_divide_applies_the_margin_before_comparing_sizes(brick: BrickFactory) -> None:
    # Bricks 0.05 apart only join within the margin; without it the row falls apart into single bricks
    model = LEGOModel(_row(brick, "gappy", _MIN_PARTS, step=1.05) + [brick("loose", y=50)])
    to_keep, to_remove = model.divide(margin_ratio=0.1, keep_ratio=1.0)
    assert (_kept(to_keep), _kept(to_remove)) == (_names("gappy", _MIN_PARTS), {"loose"})


def test_divide_keeps_a_submodel_of_exactly_the_minimum_size(brick: BrickFactory) -> None:
    to_keep, _ = LEGOModel(_row(brick, "main", _MIN_PARTS)).divide()
    assert _kept(to_keep) == _names("main", _MIN_PARTS)


def test_divide_drops_a_comparable_submodel_below_the_minimum_size(brick: BrickFactory) -> None:
    model = LEGOModel(_row(brick, "big", 20) + _row(brick, "small", _MIN_PARTS - 1, y=50))
    to_keep, to_remove = model.divide(keep_ratio=0.5)
    assert (_kept(to_keep), _kept(to_remove)) == (_names("big", 20), _names("small", _MIN_PARTS - 1))


def test_divide_keeps_nothing_when_every_submodel_is_below_the_minimum_size(brick: BrickFactory) -> None:
    model = LEGOModel(_row(brick, "main", _MIN_PARTS - 1))
    to_keep, to_remove = model.divide()
    assert (to_keep, _kept(to_remove)) == (set(), _names("main", _MIN_PARTS - 1))
