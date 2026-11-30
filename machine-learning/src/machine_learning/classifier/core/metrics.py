from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self, cast

import pandas as pd
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ConfusedPair:
    true: int
    predicted: int
    count: int
    rate: float

    def as_string(self, classes: list[str]) -> str:
        return f"{classes[self.true]}->{classes[self.predicted]}:{self.count}({self.rate:.2f})"

    def as_dict(self, classes: list[str]) -> dict[str, Any]:
        return {
            "true": classes[self.true],
            "predicted": classes[self.predicted],
            "count": self.count,
            "rate": round(self.rate, 4),
        }


@dataclass(frozen=True)
class WorstClass:
    label: int
    recall: float
    count: int

    def as_string(self, classes: list[str]) -> str:
        return f"{classes[self.label]}:{self.recall:.2f}({self.count})"

    def as_dict(self, classes: list[str]) -> dict[str, Any]:
        return {
            "class": classes[self.label],
            "recall": round(self.recall, 4),
            "count": self.count,
        }


@dataclass(frozen=True)
class AccumulatedMetrics:
    """All metrics calcualted during training:
    - Mean Reciprocal Positive Rank (MRP);
    - Mean Avarage Precision at R (MAP@R);
    - Recall at K (R@K);
    Stores loss as well, which is empty for the raw backbone baseline which is evaluated before any training.
    """

    mrp: float
    map_at_r: float
    recall_at_k: dict[int, float]
    worst_classes: list[WorstClass]
    confused_pairs: list[ConfusedPair]

    def as_string(self, classes: list[str]) -> str:
        recalls = " ".join(f"R@{k}={v:.4f}" for k, v in self.recall_at_k.items())
        base = f"{recalls} MRP={self.mrp:.4f} MAP@R={self.map_at_r:.4f}"
        misses = "WORST@1=[" + " ".join(w.as_string(classes) for w in self.worst_classes) + "]"
        confused = "CONFUSED=[" + " ".join(p.as_string(classes) for p in self.confused_pairs) + "]"
        return f"{base}\n\t{misses}\n\t{confused}"

    def scores(self) -> dict[str, float]:
        return {
            **{f"r@{k}": round(v, 4) for k, v in self.recall_at_k.items()},
            "mrp": round(self.mrp, 4),
            "map@r": round(self.map_at_r, 4),
        }

    def details(self, classes: list[str]) -> dict[str, Any]:
        return {
            "worst@1": [w.as_dict(classes) for w in self.worst_classes],
            "confused": [p.as_dict(classes) for p in self.confused_pairs],
        }

    @classmethod
    def from_sim_matrix(cls, sim: torch.Tensor, gallery_labels: torch.Tensor, query_labels: torch.Tensor) -> Self:
        return cls(
            mrp=mrp(sim, gallery_labels, query_labels),
            map_at_r=map_at_r(sim, gallery_labels, query_labels),
            recall_at_k=recall_at_k(sim, gallery_labels, query_labels, ks=(1, 3, 5, 10)),
            worst_classes=worst_classes(sim, gallery_labels, query_labels, k=1, n=5),
            confused_pairs=confused_pairs(sim, gallery_labels, query_labels, n=5),
        )


@dataclass(frozen=True)
class GalleryResult:
    name: Literal["real", "rendered", "all"]
    size: int
    metrics: AccumulatedMetrics

    @classmethod
    def from_embeddings(
        cls,
        name: Literal["real", "rendered", "all"],
        gallery_embeddings: torch.Tensor,
        gallery_labels: torch.Tensor,
        query_embeddings: torch.Tensor,
        query_labels: torch.Tensor,
    ) -> Self:
        sim = similarity_matrix(gallery_embeddings, query_embeddings)
        return cls(name, len(gallery_labels), AccumulatedMetrics.from_sim_matrix(sim, gallery_labels, query_labels))

    def as_dict(self) -> dict[str, Any]:
        return {"gallery": self.name, "size": self.size, **self.metrics.scores()}


def _runs(folds: dict[int, list[AccumulatedMetrics]]) -> list[tuple[str, int, AccumulatedMetrics]]:
    return [(str(fold), epoch, m) for fold, metrics in folds.items() for epoch, m in enumerate(metrics)]


def raw_metrics_df(folds: dict[int, list[AccumulatedMetrics]]) -> pd.DataFrame:
    return pd.DataFrame([{"fold": fold, "epoch": epoch, **m.scores()} for fold, epoch, m in _runs(folds)])


def aggregated_metrics_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    trained = raw_df[raw_df["epoch"] > 0]
    best = trained.loc[trained.groupby("fold")["mrp"].idxmax()]
    aggregated = best.drop(columns=["fold", "epoch"]).agg(["mean", "std", "var", "min", "max"]).T
    return aggregated.round(4).rename_axis("metric").reset_index()


def best_epochs(metrics_df: pd.DataFrame) -> int:
    trained = metrics_df[metrics_df["epoch"] > 0]
    return int(trained.loc[trained.groupby("fold")["mrp"].idxmax(), "epoch"].median())


def details_dict(folds: dict[int, list[AccumulatedMetrics]], classes: list[str]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for fold, epoch, m in _runs(folds):
        result.setdefault(fold, []).append({"epoch": epoch, **m.details(classes)})
    return result


def save_cv_results(base: Path, folds: dict[int, list[AccumulatedMetrics]], classes: list[str]) -> None:
    raw_file = base / "raw.csv"
    aggregated_file = base / "aggregated.csv"
    details_file = base / "details.json"
    raw_df = raw_metrics_df(folds)
    aggregated_df = aggregated_metrics_df(raw_df)
    raw_df.to_csv(raw_file, index=False)
    aggregated_df.to_csv(aggregated_file, index=False)
    details_file.write_text(json.dumps(details_dict(folds, classes), indent=2))


def save_test_results(base: Path, metrics: AccumulatedMetrics, classes: list[str], epochs: int) -> None:
    scores_file = base / "scores.csv"
    details_file = base / "details.json"
    scores_df = pd.DataFrame([{"epochs": epochs, **metrics.scores()}])
    scores_df.to_csv(scores_file, index=False)
    details_file.write_text(json.dumps(metrics.details(classes), indent=2))


def save_gallery_results(base: Path, results: list[GalleryResult], classes: list[str]) -> None:
    scores_files = base / "scores.csv"
    scores_df = pd.DataFrame([r.as_dict() for r in results])
    scores_df.to_csv(scores_files, index=False)


def similarity_matrix(gallery_embeddings: torch.Tensor, query_embeddings: torch.Tensor) -> torch.Tensor:
    """Cosine similarity matrix with shape (n_query, n_gallery). Inputs are normalized."""
    gallery_embeddings = F.normalize(gallery_embeddings, dim=1)
    query_embeddings = F.normalize(query_embeddings, dim=1)
    sim = query_embeddings @ gallery_embeddings.T
    return sim


def mrp(
    sim: torch.Tensor,
    gallery_labels: torch.Tensor,
    val_labels: torch.Tensor,
) -> float:
    indices = sim.argsort(dim=1, descending=True)
    labels = gallery_labels[indices]
    matches = labels == val_labels.unsqueeze(1)
    first_positive = matches.int().argmax(dim=1) + 1
    reciprocal_ranks = torch.where(matches.any(dim=1), 1.0 / first_positive.float(), 0.0)
    return reciprocal_ranks.mean().item()


def map_at_r(
    sim: torch.Tensor,
    gallery_labels: torch.Tensor,
    val_labels: torch.Tensor,
) -> float:
    r = (gallery_labels.unsqueeze(0) == val_labels.unsqueeze(1)).sum(dim=1)
    max_r = int(r.max().item())
    if max_r == 0:
        return 0.0
    indices = sim.topk(max_r, dim=1).indices
    ranks = torch.arange(1, max_r + 1, device=sim.device)
    matches = (gallery_labels[indices] == val_labels.unsqueeze(1)) & (ranks.unsqueeze(0) <= r.unsqueeze(1))
    precisions = matches.cumsum(dim=1) / ranks
    average_precisions = (precisions * matches).sum(dim=1) / r.clamp(min=1)
    return average_precisions.mean().item()


def recall_at_k(
    sim: torch.Tensor,
    gallery_labels: torch.Tensor,
    val_labels: torch.Tensor,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[int, float]:
    indices = sim.topk(max(ks), dim=1).indices
    labels = gallery_labels[indices]
    matches = labels == val_labels.unsqueeze(1)
    return {k: matches[:, :k].any(dim=1).float().mean().item() for k in ks}


def worst_classes(
    sim: torch.Tensor, gallery_labels: torch.Tensor, val_labels: torch.Tensor, k: int = 3, n: int = 5
) -> list[WorstClass]:
    indices = sim.topk(k, dim=1).indices
    labels = gallery_labels[indices]
    matches = labels == val_labels.unsqueeze(1)
    recall = matches.any(dim=1).float()
    sums = torch.bincount(val_labels, weights=recall)
    counts = torch.bincount(val_labels)
    present = counts > 0
    per_class = sums[present] / counts[present]
    class_counts = counts[present]
    class_labels = present.nonzero().squeeze(1)
    by_count = class_counts.argsort(descending=True, stable=True)
    order = by_count[per_class[by_count].argsort(stable=True)][:n]
    return [WorstClass(int(class_labels[i]), float(per_class[i]), int(class_counts[i])) for i in order]


def confused_pairs(sim: torch.Tensor, gallery_labels: torch.Tensor, val_labels: torch.Tensor, n: int = 5) -> list[ConfusedPair]:
    predicted = gallery_labels[sim.argmax(dim=1)]
    wrong = predicted != val_labels
    n_classes = int(torch.maximum(gallery_labels.max(), val_labels.max()).item()) + 1
    pair_ids, counts = cast(
        tuple[torch.Tensor, torch.Tensor],
        torch.unique(val_labels[wrong] * n_classes + predicted[wrong], return_counts=True),  # pyright: ignore[reportUnknownMemberType]
    )
    totals = torch.bincount(val_labels, minlength=n_classes)
    true = pair_ids // n_classes
    rates = counts / totals[true]
    by_rate = rates.argsort(descending=True, stable=True)
    order = by_rate[counts[by_rate].argsort(descending=True, stable=True)][:n]
    return [ConfusedPair(int(true[i]), int(pair_ids[i] % n_classes), int(counts[i]), float(rates[i])) for i in order]
