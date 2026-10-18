from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from preprocessing.standardization.models import BoundingBox, Vec3


class StandardizeConfig(BaseModel):
    """Size and placement that every model is normalized to."""

    target_size: float = Field(
        default=5,
        gt=0,
        description="Target's bounding box size in blender units after standardization.",
    )
    target_location: tuple[float, float, float] = Field(
        default=(0, 0, 0),
        description="""
            Target's anchor world coordinates after standardizaiton. 
            The bottommost point of the target will be at provided Z.
        """,
    )
    touch_margin: float = Field(
        default=0.1,
        ge=0,
        le=1,
        description="""
            Margin determines when two parts are considered as touching ones while performing clustering operation.
            Value is a percent of typical part size of given model.
        """,
    )
    keep_ratio: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description="""
            Ratio determines which submodels found by clustering are kept. 
            A submodel is kept when its part count is at least this fraction of the largest submodel's part count. 
            Smaller ones are removed.
        """,
    )
    min_up_agreement: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="""
            Maximum allowed deviation of the evaluated up vector from the standard up vector (0, 0, 1).
            If the deviation exceeds this threshold, the standard up vector is used instead.
        """,
    )
    keep_orientation: frozenset[str] = Field(
        default=frozenset(),
        description="""
            List of models that should always take default orientation taken from loaded model definition.
            Rotation based on stub direction will not be performed.
        """,
    )
    override_margin: dict[str, float] = Field(
        default={},
        description="List of models that should have margin values other than specified earlier.",
    )

    @property
    def eye_location(self) -> Vec3:
        return np.full(3, self.target_size * 2, dtype=np.float64)

    def scaling_factor(self, bbox: BoundingBox) -> float:
        box_size = bbox.longest_dim
        return self.target_size / box_size


class ToolsConfig(BaseModel):
    ldraw_library: str = Field(
        description="""
            Path to 'ldraw-library' needed to successfully load .ldr models into Blender.
            Source: https://library.ldraw.org
        """,
    )
    lxf2ldr: str = Field(
        description="""
            Path to 'lxf2ldr' executable needed to convert .lxf models to .ldr ones. 
            Source: https://gitlab.com/sylvainls/lxf2ldr
        """
    )


class SharedConfig(BaseModel):
    standardize_config: StandardizeConfig = Field(alias="standardization")
    tools_config: ToolsConfig = Field(alias="tools")

    @classmethod
    def load(cls, file: Path) -> SharedConfig:
        with open(file, "rb") as file_handle:
            return cls.model_validate(tomllib.load(file_handle))
