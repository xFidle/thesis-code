from dataclasses import dataclass
from typing import Self

import torch
import torch.nn.functional as F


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
    loss: float | None = None

    def __str__(self) -> str:
        recalls = " ".join(f"R@{k}={v:.4f}" for k, v in self.recall_at_k.items())
        scores = f"{recalls} MRP={self.mrp:.4f} MAP@R={self.map_at_r:.4f}"
        return scores if self.loss is None else f"loss={self.loss:.4f} {scores}"

    @classmethod
    def from_sim_matrix(
        cls, sim: torch.Tensor, gallery_labels: torch.Tensor, query_labels: torch.Tensor, loss: float | None = None
    ) -> Self:
        return cls(
            mrp=mrp(sim, gallery_labels, query_labels),
            map_at_r=map_at_r(sim, gallery_labels, query_labels),
            recall_at_k=recall_at_k(sim, gallery_labels, query_labels, (1, 3, 5, 10)),
            loss=loss,
        )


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
