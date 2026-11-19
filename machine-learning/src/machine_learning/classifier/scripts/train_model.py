import json
import shutil
from pathlib import Path

import numpy as np
import torch

from machine_learning.classifier.core.config import Config
from machine_learning.classifier.core.dataset import DatasetsBundle, DatasetTransforms
from machine_learning.classifier.core.loop import cross_validation
from machine_learning.classifier.core.metrics import aggregated_metrics_df, details_dict, raw_metrics_df
from machine_learning.classifier.core.model import EmbeddingModel


def train_model(
    config_path: Path,
    output: Path | None = None,
    log_level: str = "INFO",
    log_file_outputs: list[Path] | None = None,
) -> None:
    cfg = Config.load(config_path)
    rng = np.random.default_rng(seed=cfg.seed)
    _ = torch.manual_seed(cfg.seed)  # pyright: ignore[reportUnknownMemberType]

    transforms = DatasetTransforms.from_config(cfg.augmentations)
    bundle = DatasetsBundle.create(cfg.dataset, transforms, rng)

    model = EmbeddingModel(cfg.model)
    _, cv_metrics = cross_validation(model, cfg.learning, bundle.cv, bundle.classes, rng)

    if output:
        base = output / "selection" / f"{config_path.stem}"
        base.mkdir(exist_ok=True, parents=True)

        config_file = base / "config.yaml"
        raw_metrics_file = base / "raw.csv"
        aggregated_metrics_file = base / "aggregated.csv"
        details_file = base / "details.json"

        raw_df = raw_metrics_df(cv_metrics)
        aggregated_df = aggregated_metrics_df(raw_df)

        raw_df.to_csv(raw_metrics_file, index=False)
        aggregated_df.to_csv(aggregated_metrics_file, index=False)
        details_file.write_text(json.dumps(details_dict(cv_metrics, bundle.classes), indent=2))
        shutil.copy(config_path, config_file)
