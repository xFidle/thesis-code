from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.spatial import ConvexHull


@dataclass(frozen=True)
class ModelOutline:
    id: str
    outline: ConvexHull

    @classmethod
    def from_points(cls, model_id: str, points: npt.NDArray[np.float64]) -> ModelOutline:
        return cls(id=model_id, outline=ConvexHull(points))

    @property
    def hull(self) -> npt.NDArray[np.float64]:
        return self.outline.points[self.outline.vertices]

    @property
    def center(self) -> npt.NDArray[np.float64]:
        return self.outline.points.mean(axis=0)

    @property
    def radius(self) -> np.float64:
        return np.linalg.norm(self.outline.points - self.center, axis=1).max()
