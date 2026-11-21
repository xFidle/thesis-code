from pathlib import Path
from typing import cast

import numpy as np
import optuna
import torch

from machine_learning.classifier.core.config import Config
from machine_learning.classifier.core.dataset import DatasetsBundle, DatasetTransforms
from machine_learning.classifier.core.loop import cross_validation
from machine_learning.classifier.core.metrics import AccumulatedMetrics, save_cv_results
from machine_learning.classifier.core.model import EmbeddingModel


def tune_hiperparameters(
    config_path: Path,
    output: Path | None = None,
    n_trials: int = 15,
    storage: Path | None = None,
    log_level: str = "INFO",
    log_file_outputs: list[Path] | None = None,
) -> None:

    def eval_function(trial: optuna.trial.Trial) -> float:
        cfg = Config.load(config_path, context={"trial": trial})
        rng = np.random.default_rng(seed=cfg.seed)
        _ = torch.manual_seed(cfg.seed)  # pyright: ignore[reportUnknownMemberType]
        transforms = DatasetTransforms.from_config(cfg.augmentations)
        bundle = DatasetsBundle.create(cfg.dataset, transforms, rng)
        model = EmbeddingModel(cfg.model)
        _, cv_metrics = cross_validation(model, cfg.learning, bundle.cv, bundle.classes, rng)
        trial.set_user_attr("bundle", bundle)
        trial.set_user_attr("cv_metrics", cv_metrics)
        return float(np.mean([max(m.mrp for m in fold[1:]) for fold in cv_metrics.values()]))

    study = optuna.create_study(
        study_name=config_path.stem,
        storage=f"sqlite:///{storage}" if storage else None,
        direction="maximize",
        load_if_exists=True,
    )
    study.optimize(eval_function, n_trials=n_trials)

    best_config = Config.load(config_path, context={"trial": study.best_trial})
    best_bundle, best_metrics = (
        cast(DatasetsBundle, study.best_trial.user_attrs["bundle"]),
        cast(dict[int, list[AccumulatedMetrics]], study.best_trial.user_attrs["cv_metrics"]),
    )

    if output:
        base = output / "tuning" / config_path.stem
        base.mkdir(exist_ok=True, parents=True)
        best_config.save(base / "config.yaml")
        save_cv_results(base, best_metrics, best_bundle.classes)
