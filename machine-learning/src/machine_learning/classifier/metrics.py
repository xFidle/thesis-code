from dataclasses import asdict, dataclass
from typing import Self, cast

import pandas as pd
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ConfusedPair:
    true: int
    predicted: int
    count: int
    rate: float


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
    worst_classes: dict[int, float]
    confused_pairs: list[ConfusedPair]

    def as_string(self, classes: list[str]) -> str:
        recalls = " ".join(f"R@{k}={v:.4f}" for k, v in self.recall_at_k.items())
        base = f"{recalls} MRP={self.mrp:.4f} MAP@R={self.map_at_r:.4f}"
        misses = "WORST@1=[" + " ".join(f"{classes[i]}:{recall:.2f}" for i, recall in self.worst_classes.items()) + "]"
        confused = (
            "CONFUSED=["
            + " ".join(f"{classes[p.true]}->{classes[p.predicted]}:{p.count}({p.rate:.2f})" for p in self.confused_pairs)
            + "]"
        )
        scores = f"{base}\n\t{misses}\n\t{confused}"
        return scores

    @classmethod
    def from_sim_matrix(
        cls, sim: torch.Tensor, gallery_labels: torch.Tensor, query_labels: torch.Tensor, loss: float | None = None
    ) -> Self:
        return cls(
            mrp=mrp(sim, gallery_labels, query_labels),
            map_at_r=map_at_r(sim, gallery_labels, query_labels),
            recall_at_k=recall_at_k(sim, gallery_labels, query_labels, ks=(1, 3, 5, 10)),
            worst_classes=worst_classes(sim, gallery_labels, query_labels, k=1, n=5),
            confused_pairs=confused_pairs(sim, gallery_labels, query_labels, n=5),
        )

    def to_df(self) -> pd.DataFrame:
        return pd.json_normalize(asdict(self))


def metrics_as_csv(metrics: list[AccumulatedMetrics]) -> pd.DataFrame:
    return pd.json_normalize([{"epoch": i, **asdict(m)} for i, m in enumerate(metrics)], sep="_")


def similarity_matrix(gallery_embeddings: torch.Tensor, val_embeddings: torch.Tensor) -> torch.Tensor:
    """Cosine similarity matrix with shape (n_query, n_gallery). Inputs are normalized."""
    gallery_embeddings = F.normalize(gallery_embeddings, dim=1)
    val_embeddings = F.normalize(val_embeddings, dim=1)
    sim = val_embeddings @ gallery_embeddings.T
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
) -> dict[int, float]:
    indices = sim.topk(k, dim=1).indices
    labels = gallery_labels[indices]
    matches = labels == val_labels.unsqueeze(1)
    recall = matches.any(dim=1).float()
    sums = torch.bincount(val_labels, weights=recall)
    counts = torch.bincount(val_labels)
    present = counts > 0
    per_class = sums[present] / counts[present]
    class_labels = present.nonzero().squeeze(1)
    order = per_class.argsort()[:n]
    return {int(c): float(r) for c, r in zip(class_labels[order], per_class[order], strict=True)}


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
    by_count = counts.argsort(descending=True, stable=True)
    order = by_count[rates[by_count].argsort(descending=True, stable=True)][:n]
    return [ConfusedPair(int(true[i]), int(pair_ids[i] % n_classes), int(counts[i]), float(rates[i])) for i in order]
