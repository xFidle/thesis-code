from dataclasses import dataclass
from enum import StrEnum
from typing import cast

import open_clip  # pyright: ignore[reportMissingTypeStubs]
import torch
import torch.nn.functional as F
from PIL import Image
from pydantic import BaseModel


class Label(StrEnum):
    ASSEMBLED_SET = "ASSEMBLED_SET"
    BOX = "BOX"
    INSTRUCTIONS = "INSTRUCTIONS"
    MINIFIGURE = "MINIFIGURE"
    PARTS = "PARTS"
    SCREENSHOT = "SCREENSHOT"


class ClipConfig(BaseModel):
    prompts: dict[Label, list[str]]
    model_name: str = "ViT-B-32"
    pretrained: str = "laion2b_s34b_b79k"
    confidence_threshold: float = 0.5


@dataclass(frozen=True)
class ClipPrediction:
    label: Label
    probas: dict[Label, float]
    embedding: list[float]
    is_assembled_set: bool


class ClipModel:
    def __init__(self, cfg: ClipConfig) -> None:
        model, _, preprocess = open_clip.create_model_and_transforms(  # pyright: ignore
            model_name=cfg.model_name, pretrained=cfg.pretrained
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = cast(open_clip.CLIP, model)
        self.model.eval()
        self.model.to(self.device)
        self.preprocess = preprocess

        self.tokenizer = open_clip.get_tokenizer(model_name=cfg.model_name)  # pyright: ignore
        self._labels = list(cfg.prompts.keys())
        self._text_features = self._encode_prompts(cfg.prompts)
        self.confidence_threshold = cfg.confidence_threshold

    @torch.inference_mode()
    def _encode_prompts(self, prompts_dict: dict[Label, list[str]]) -> torch.Tensor:
        results: dict[Label, torch.Tensor] = {}
        for label, prompts in prompts_dict.items():
            tokens = self.tokenizer(prompts).to(self.device)
            features = self.model.encode_text(tokens, normalize=False)  # pyright: ignore
            features = F.normalize(features, dim=-1)
            label_features = features.mean(dim=0)
            results[label] = F.normalize(label_features, dim=-1)
        return torch.stack(list(results.values()))

    @torch.inference_mode()
    def forward(self, image: Image.Image) -> ClipPrediction:
        img = self.preprocess(image).unsqueeze(0).to(self.device)  # pyright: ignore
        features = self.model.encode_image(img)  # pyright: ignore
        features = F.normalize(features, dim=-1)
        text_probas = cast(list[float], (100.0 * features @ self._text_features.T).softmax(dim=-1)[0].tolist())  # pyright: ignore
        probas: dict[Label, float] = dict(zip(self._labels, text_probas, strict=True))
        return ClipPrediction(
            label=max(probas, key=probas.__getitem__),
            probas=probas,
            embedding=cast(list[float], features[0].tolist()),  # pyright: ignore
            is_assembled_set=probas.get(Label.ASSEMBLED_SET, 0.0) >= self.confidence_threshold,
        )
