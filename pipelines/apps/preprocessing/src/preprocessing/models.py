from __future__ import annotations

import functools
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, TypeAlias, TypeVar, cast

import numpy as np
import numpy.typing as npt
import trimesh

T = TypeVar("T")
Vec3: TypeAlias = npt.NDArray[np.float64]
Mat3: TypeAlias = npt.NDArray[np.float64]
Points: TypeAlias = npt.NDArray[np.float64]


class Intersectable(ABC, Generic[T]):
    """
    Geometry that can be tested for contact against another of its kind, so the domain can ask whether
    two parts touch without knowing what answers it - a bounding box, a BVH tree over the real mesh.
    Falsy means no contact; what a hit carries is up to the implementation.
    """

    data: T

    @abstractmethod
    def __and__(self, other: Intersectable[T]) -> Any | None: ...

    @abstractmethod
    def within(self, other: Intersectable[T], margin: float) -> bool:
        """Whether the two models touch or come no further apart than the margin."""


@dataclass(frozen=True, eq=False)
class BoundingBox:
    """Axis-aligned bounding box in world space."""

    min_vertex: Vec3
    max_vertex: Vec3

    @classmethod
    def from_corners(cls, corners: npt.ArrayLike, world_matrix: npt.ArrayLike) -> BoundingBox:
        """Fold an object's local corners through its 4x4 world matrix into the box that spans them."""
        local = np.asarray(corners, dtype=np.float64).reshape(-1, 3)
        homogeneous = np.hstack([local, np.ones((len(local), 1))])
        world = (homogeneous @ np.asarray(world_matrix, dtype=np.float64).T)[:, :3]
        return cls(min_vertex=world.min(axis=0), max_vertex=world.max(axis=0))

    @staticmethod
    def from_many_boxes(boxes: list[BoundingBox]) -> BoundingBox:
        """The smallest box spanning every box given."""
        min_v = np.min([b.min_vertex for b in boxes], axis=0)
        max_v = np.max([b.max_vertex for b in boxes], axis=0)
        return BoundingBox(min_vertex=min_v, max_vertex=max_v)

    @classmethod
    def from_points(cls, points: Points) -> BoundingBox:
        """Box covering all provided points."""
        return cls(min_vertex=points.min(axis=0), max_vertex=points.max(axis=0))

    @property
    def center(self) -> Vec3:
        """Center of the box."""
        return (self.min_vertex + self.max_vertex) / 2

    @property
    def volume(self) -> float:
        """Volume of the box."""
        return float(np.prod(self.dimensions))

    @property
    def dimensions(self) -> Vec3:
        """Distance between max and min vertices."""
        return self.max_vertex - self.min_vertex

    @property
    def longest_dim(self) -> float:
        """Longest side of the box."""
        return float(self.dimensions.max())

    def expanded(self, margin: float) -> BoundingBox:
        """Box expanded by the given margin from each side."""
        return BoundingBox(min_vertex=self.min_vertex - margin, max_vertex=self.max_vertex + margin)

    def __eq__(self, other: object) -> bool:
        other = cast(BoundingBox, other)
        return np.array_equal(self.min_vertex, other.min_vertex) and np.array_equal(self.max_vertex, other.max_vertex)

    def __and__(self, other: BoundingBox) -> BoundingBox | None:
        min_v = np.maximum(self.min_vertex, other.min_vertex)
        max_v = np.minimum(self.max_vertex, other.max_vertex)
        if (min_v > max_v).any():
            return None
        return BoundingBox(min_vertex=min_v, max_vertex=max_v)


@dataclass(frozen=True)
class LEGOPart:
    """A single mesh object in the scene together with its world-space bounding box, hull points and up direction."""

    name: str
    vertices: Points
    up: Vec3
    bbox: BoundingBox
    mesh: Intersectable[Any]


_DOWN = np.array([0.0, 0.0, -1.0])


def _rotation_between(source: Vec3, target: Vec3) -> Mat3:
    """The smallest rotation turning one unit vector onto another."""
    axis = np.cross(source, target)
    sin, cos = np.linalg.norm(axis), np.dot(source, target)
    if sin < 1e-12:
        # First case handles 0 degrees, second 180 degrees
        return np.eye(3) if cos > 0 else np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + k + k @ k * ((1 - cos) / sin**2)


@dataclass(frozen=True)
class RestingPose:
    """
    An orientation the model rests in on a flat floor.
    `rotation` turns it from its authored orientation,
    `probability` is the chance of landing in it when dropped at random,
    `uprightness` is how vertical the model's up ends up in compare to some vector.
    """

    rotation: Mat3
    probability: float
    uprightness: float

    @property
    def tilt(self) -> float:
        """Angle, in degrees, the model is turned away from its authored orientation."""
        return np.degrees(np.arccos(np.clip(self.rotation[2, 2], -1.0, 1.0)))


class LEGOModel:
    """One LEGO Model loaded via loader. It can be composed of multiple submodels."""

    MIN_PARTS: ClassVar[int] = 15

    def __init__(self, parts: list[LEGOPart]) -> None:
        self.parts = parts
        self.bbox = BoundingBox.from_many_boxes([p.bbox for p in parts])

    @property
    def anchor_location(self) -> Vec3:
        """Center of the model's footprint at the bottom of its lowest part."""
        center_x, center_y, _ = self.bbox.center
        return np.array([center_x, center_y, self.bbox.min_vertex[2]])

    @property
    def center_translation(self) -> Vec3:
        """Model's transaltion to center point."""
        return -self.anchor_location

    @property
    def blender_parts(self) -> list[str]:
        """List of parts names that model is composed of."""
        return [p.name for p in self.parts]

    @property
    def typical_part_size(self) -> float:
        """Median of parts' size that create the model."""
        return float(np.median([p.bbox.longest_dim for p in self.parts]))

    @functools.cached_property
    def vertices(self) -> Points:
        """List of vertices of each part that create the model in world coordinates."""
        return np.concatenate([p.vertices for p in self.parts])

    @property
    def up(self) -> tuple[Vec3, float]:
        """The model's up as a vote of its parts' up directions, bigger parts weighing more and how strongly parts agree on it."""
        directions = np.array([p.up for p in self.parts])
        weights = np.array([max(p.bbox.volume, 1e-12) for p in self.parts])
        vote = (directions * weights[:, None]).sum(axis=0) / weights.sum()
        agreement = float(np.linalg.norm(vote))
        return vote / agreement, agreement

    @property
    def center_of_mass(self) -> Vec3:
        """
        Parts weigh in proportion to their bounding boxes, so a large brick outweighs its detailed studs.
        Vertex centroids rather than box centers keep the result inside the convex hull.
        """
        centroids = [p.vertices.mean(axis=0) for p in self.parts]
        weights = [max(p.bbox.volume, 1e-12) for p in self.parts]
        return np.average(centroids, axis=0, weights=weights)

    def stable_rotations(self) -> list[tuple[Mat3, float]]:
        """
        Every way the model can rest on a flat floor - one convex hull face on the floor with the center of mass
        above it - as a rotation from its current orientation.
        """
        hull = trimesh.PointCloud(np.round(self.vertices, 2)).convex_hull
        transforms, probabilities = cast(
            tuple[Points, Points],
            trimesh.poses.compute_stable_poses(hull, center_mass=self.center_of_mass),  # pyright: ignore[reportUnknownMemberType]
        )
        return [
            # 'R.T @ _DOWN' finds which side trimesh puts on the floor
            (_rotation_between(transform[:3, :3].T @ _DOWN, _DOWN), probability)
            for transform, probability in zip(transforms, probabilities, strict=True)
        ]

    def resting_pose(self, up: Vec3) -> RestingPose:
        """The stable pose that stands the model's up closest to vertical, the more likely one among equals."""
        poses = [RestingPose(r, p, (r @ up)[2]) for r, p in self.stable_rotations()]
        return max(poses, key=lambda pose: (pose.uprightness, pose.probability))

    def posed_bbox(self, rotation: Mat3) -> BoundingBox:
        """Bounding box of the model turned by the rotation about the world origin."""
        return BoundingBox.from_points(self.vertices @ rotation.T)

    def cluster(self, margin_ratio: float = 0.0) -> set[LEGOModel]:
        """
        Group parts into connected components of touching parts, one submodel per component.
        Parts closer than `margin_ratio` of the typical part size count as touching, so bricks
        that only nearly meet still stay together.
        """
        n = len(self.parts)
        margin = margin_ratio * self.typical_part_size
        boxes = [p.bbox.expanded(margin / 2) for p in self.parts]

        adjacency: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if (boxes[i] & boxes[j]) is None:
                    continue

                if self.parts[i].mesh.within(self.parts[j].mesh, margin):
                    adjacency[i].append(j)
                    adjacency[j].append(i)

        visited: list[bool] = [False] * n
        components: list[list[LEGOPart]] = []
        for start in range(n):
            if visited[start]:
                continue
            visited[start] = True
            stack = [start]
            component: list[LEGOPart] = []
            while stack:
                index = stack.pop()
                component.append(self.parts[index])
                for neighbor in adjacency[index]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        stack.append(neighbor)
            components.append(component)

        return {LEGOModel(parts) for parts in components}

    def divide(self, margin_ratio: float = 0.0, keep_ratio: float = 1.0) -> tuple[set[LEGOModel], set[LEGOModel]]:
        """Divide original model into submodels using `cluster` method. Keep only those that have at least `keep_ratio` parts of biggest submodel."""
        submodels = self.cluster(margin_ratio)
        largest = max(len(m.parts) for m in submodels)
        to_keep = {m for m in submodels if len(m.parts) >= keep_ratio * largest and len(m.parts) >= self.MIN_PARTS}
        return to_keep, submodels - to_keep
