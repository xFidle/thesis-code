from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Self

import pandas as pd
from ultralytics.utils.files import file_size


@dataclass(frozen=True)
class Metrics:
    precision: float
    recall: float
    map50: float
    map50_95: float

    @classmethod
    def from_results(cls, results: dict[str, float]) -> Self:
        return cls(
            precision=results["metrics/precision(B)"],
            recall=results["metrics/recall(B)"],
            map50=results["metrics/mAP50(B)"],
            map50_95=results["metrics/mAP50-95(B)"],
        )


def best_epoch(results: Path) -> int:
    df = pd.read_csv(results)
    return int(df["epoch"].iloc[df["metrics/mAP50-95(B)"].argmax()])


@dataclass(frozen=True)
class QualityMetrics:
    model: str
    precision: float
    recall: float
    map50: float
    map50_95: float

    @classmethod
    def from_results(cls, model: Path, results: dict[str, float]) -> Self:
        return cls(model=model.name, **asdict(Metrics.from_results(results)))

    def save(self, file: Path) -> None:
        pd.DataFrame([asdict(self)]).round(4).to_csv(file, index=False)


@dataclass(frozen=True)
class SpeedMetrics:
    model: str
    size_mb: float
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    latency_ms: float
    fps: float

    @classmethod
    def from_results(cls, model: Path, speed: dict[str, float]) -> Self:
        return cls(
            model=model.name,
            size_mb=file_size(model),
            preprocess_ms=speed["preprocess"],
            inference_ms=speed["inference"],
            postprocess_ms=speed["postprocess"],
            latency_ms=speed["preprocess"] + speed["inference"] + speed["postprocess"],
            fps=1000 / speed["inference"],
        )

    def save(self, file: Path) -> None:
        pd.DataFrame([asdict(self)]).round(4).to_csv(file, index=False)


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
