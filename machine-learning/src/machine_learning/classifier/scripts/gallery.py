from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from machine_learning.classifier.core.augmentations import Augmentations
from machine_learning.classifier.core.config import Config
from machine_learning.classifier.core.dataset import DatasetTransforms, ImageDataset, LabeledFiles
from machine_learning.classifier.core.metrics import GalleryResult, save_gallery_results
from machine_learning.classifier.core.model import EmbeddingModel
from machine_learning.config import DEVICE


def _embed(model: EmbeddingModel, files: LabeledFiles, tf: Augmentations, cfg: Config) -> tuple[torch.Tensor, torch.Tensor]:
    dataset = ImageDataset(files.entries(range(len(files)), tf))
    loader = DataLoader(dataset, batch_size=cfg.learning.batch_size, num_workers=cfg.learning.n_workers)
    return model.extract_embeddings(loader, DEVICE)


def gallery(run: Path, output: Path) -> None:
    cfg = Config.load(run / "config.yaml")
    assert cfg.evaluation is not None, "In `gallery` mode `evaluation_dataset` must be set."

    model = EmbeddingModel.from_state(cfg.model, torch.load(run / "model.pt", map_location=DEVICE)).to(DEVICE)
    model.eval()

    eval_tf = Augmentations(DatasetTransforms.from_config(cfg.augmentations).eval)
    real, rendered, test = cfg.evaluation.real, cfg.evaluation.rendered, cfg.evaluation.test

    real_emb, real_lab = _embed(model, real, eval_tf, cfg)
    rend_emb, rend_lab = _embed(model, rendered, eval_tf, cfg)
    test_emb, test_lab = _embed(model, test, eval_tf, cfg)
    all_emb, all_lab = torch.cat([real_emb, rend_emb]), torch.cat([real_lab, rend_lab])

    results = [
        GalleryResult.from_embeddings("real", real_emb, real_lab, test_emb, test_lab),
        GalleryResult.from_embeddings("rendered", rend_emb, rend_lab, test_emb, test_lab),
        GalleryResult.from_embeddings("all", all_emb, all_lab, test_emb, test_lab),
    ]
    save_gallery_results(output, results, real.classes)
