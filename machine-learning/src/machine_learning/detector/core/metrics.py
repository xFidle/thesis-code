from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Self

import pandas as pd


@dataclass(frozen=True)
class Metrics:
    epoch: float
    precision: float
    recall: float
    map50: float
    map50_95: float

    @classmethod
    def from_results(cls, results: dict[str, float], epoch: int) -> Self:
        return cls(
            epoch=epoch,
            precision=results["metrics/precision(B)"],
            recall=results["metrics/recall(B)"],
            map50=results["metrics/mAP50(B)"],
            map50_95=results["metrics/mAP50-95(B)"],
        )


@dataclass(frozen=True)
class AggregatedMetrics:
    mean: Metrics
    std: Metrics
    var: Metrics
    min: Metrics
    max: Metrics
    median: Metrics

    @classmethod
    def from_folds(cls, folds: list[Metrics]) -> Self:
        df = pd.DataFrame([asdict(m) for m in folds])
        stats = {f.name: df.agg(f.name) for f in fields(cls)}
        return cls(**{stat: Metrics(**{str(k): float(v) for k, v in s.items()}) for stat, s in stats.items()})

    def save(self, file: Path) -> None:
        df = pd.DataFrame({f.name: asdict(getattr(self, f.name)) for f in fields(self)})
        df.round(4).rename_axis("metric").reset_index().to_csv(file, index=False)

    @classmethod
    def load(cls, file: Path) -> Self:
        df = pd.read_csv(file, index_col="metric")
        return cls(**{stat: Metrics(**{str(k): float(v) for k, v in df[stat].items()}) for stat in df.columns})
