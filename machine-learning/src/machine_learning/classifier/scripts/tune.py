from __future__ import annotations

import tempfile
from pathlib import Path
from typing import cast

import numpy as np
import optuna
import optuna.artifacts
import torch

from machine_learning.classifier.core.config import Config
from machine_learning.classifier.core.dataset import DatasetsBundle, DatasetTransforms
from machine_learning.classifier.core.loop import cross_validation
from machine_learning.classifier.core.metrics import save_cv_results
from machine_learning.classifier.core.model import EmbeddingModel


def tune(
    config_path: Path,
    output: Path,
    n_trials: int = 15,
    storage: Path | None = None,
    log_level: str = "INFO",
    log_file_outputs: list[Path] | None = None,
) -> None:
    artifacts_dir = (storage.parent if storage else output) / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    artifact_store = optuna.artifacts.FileSystemArtifactStore(artifacts_dir)

    def eval_function(trial: optuna.trial.Trial) -> float:
        cfg = Config.load(config_path, context={"trial": trial})
        rng = np.random.default_rng(seed=cfg.seed)
        _ = torch.manual_seed(cfg.seed)  # pyright: ignore[reportUnknownMemberType]
        transforms = DatasetTransforms.from_config(cfg.augmentations)
        bundle = DatasetsBundle.create(cfg.dataset, transforms, rng)
        model = EmbeddingModel(cfg.model)
        _, cv_metrics = cross_validation(model, cfg.learning, bundle.cv, bundle.classes, rng)
        with tempfile.TemporaryDirectory() as tmp:
            save_cv_results(Path(tmp), cv_metrics, bundle.classes)
            artifacts = {
                f.name: optuna.artifacts.upload_artifact(artifact_store=artifact_store, file_path=str(f), study_or_trial=trial)
                for f in Path(tmp).iterdir()
            }
        trial.set_user_attr("artifacts", artifacts)
        return float(np.mean([max(m.mrp for m in fold[1:]) for fold in cv_metrics.values()]))

    study = optuna.create_study(
        study_name=config_path.stem,
        storage=f"sqlite:///{storage}" if storage else None,
        direction="maximize",
        load_if_exists=True,
    )
    study.optimize(eval_function, n_trials=n_trials)

    best_config = Config.load(config_path, context={"trial": study.best_trial})
    best_config.save(output / "config.yaml")
    for name, artifact_id in cast(dict[str, str], study.best_trial.user_attrs["artifacts"]).items():
        optuna.artifacts.download_artifact(artifact_store=artifact_store, file_path=str(output / name), artifact_id=artifact_id)
