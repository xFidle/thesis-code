from __future__ import annotations

from typing import Annotated, Any, Literal, cast

import optuna
from pydantic import BaseModel, BeforeValidator, Field, TypeAdapter, ValidationInfo


class _SuggestInt(BaseModel, frozen=True):
    kind: Literal["int"]
    name: str

    low: int
    high: int
    log: bool = False

    def suggest(self, trial: optuna.trial.Trial) -> int:
        return trial.suggest_int(**self.model_dump(exclude={"kind"}))


class _SuggestFloat(BaseModel, frozen=True):
    kind: Literal["float"]
    name: str

    low: float
    high: float
    log: bool = False

    def suggest(self, trial: optuna.trial.Trial) -> float:
        return trial.suggest_float(**self.model_dump(exclude={"kind"}))


class _SuggestCategorical(BaseModel, frozen=True):
    kind: Literal["categorical"]
    name: str

    choices: list[Any]

    def suggest(self, trial: optuna.trial.Trial) -> Any:
        return trial.suggest_categorical(**self.model_dump(exclude={"kind"}))  # pyright: ignore[reportUnknownVariableType]


type _Suggest = Annotated[_SuggestInt | _SuggestFloat | _SuggestCategorical, Field(discriminator="kind")]


def _resolve_suggest(value: Any, info: ValidationInfo) -> Any:
    match value:
        case {"suggest": spec}:
            trial: optuna.trial.Trial | None = (cast(dict[str, Any], info.context) or {}).get("trial")
            if trial is None:
                raise ValueError("Suggest requires optuna trial setup.")
            return TypeAdapter(_Suggest).validate_python(spec).suggest(trial)
        case _:
            return value


type Suggestable[T] = Annotated[T, BeforeValidator(_resolve_suggest)]
