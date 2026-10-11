from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from rendering.dataset.output import DatasetOutput, ModelOutput, render_frames

TOTAL = 5


class Crash(Exception): ...


class FakeFrame:
    def __init__(self, index: int) -> None:
        self.index = index

    def render(self) -> Image.Image:
        return Image.new("RGB", (4, 4))

    def manifest(self, image: Path) -> dict[str, Any]:
        return {"sample": self.index, "image": image.name}


class Recorder:
    """Frame factory remembering which indices were requested, optionally crashing at one of them."""

    def __init__(self, crash_at: int | None = None) -> None:
        self.created: list[int] = []
        self.crash_at = crash_at

    def __call__(self, index: int) -> FakeFrame:
        if index == self.crash_at:
            raise Crash
        self.created.append(index)
        return FakeFrame(index)


def _run(output: ModelOutput, create: Recorder, resave: bool = False) -> None:
    render_frames(output, create, output.already_rendered(resave), TOTAL, lambda: None)


def _records(output: ModelOutput) -> list[dict[str, Any]]:
    return [json.loads(line) for line in output.samples_file.read_text().splitlines()]


# =================================
# `ModelOutput` and `render_frames`
# =================================
def test_render_frames_saves_every_image_with_its_record_in_order(tmp_path: Path) -> None:
    output = ModelOutput(tmp_path / "model")
    create = Recorder()
    _run(output, create)
    assert create.created == list(range(TOTAL))
    assert [record["sample"] for record in _records(output)] == list(range(TOTAL))


def test_render_frames_resumes_after_the_frames_already_rendered(tmp_path: Path) -> None:
    output = ModelOutput(tmp_path)
    render_frames(output, Recorder(), output.already_rendered(resave=False), 2, lambda: None)
    create = Recorder()
    _run(output, create)
    assert create.created == [2, 3, 4]
    assert len(_records(output)) == TOTAL


def test_render_frames_renders_nothing_when_more_frames_exist_than_requested(tmp_path: Path) -> None:
    output = ModelOutput(tmp_path)
    _run(output, Recorder())
    create = Recorder()
    render_frames(output, create, output.already_rendered(resave=False), 3, lambda: None)
    assert create.created == []
    assert len(_records(output)) == TOTAL


def test_prepare_with_resave_starts_over(tmp_path: Path) -> None:
    output = ModelOutput(tmp_path)
    _run(output, Recorder())
    create = Recorder()
    _run(output, create, resave=True)
    assert create.created == list(range(TOTAL))
    assert len(_records(output)) == TOTAL


def test_render_frames_keeps_the_frames_rendered_before_a_crash(tmp_path: Path) -> None:
    output = ModelOutput(tmp_path)
    with pytest.raises(Crash):
        _run(output, Recorder(crash_at=3))
    assert len(_records(output)) == 3
    create = Recorder()
    _run(output, create)
    assert create.created == [3, 4]
    assert len(_records(output)) == TOTAL


def test_prepare_drops_a_half_written_record(tmp_path: Path) -> None:
    output = ModelOutput(tmp_path)
    render_frames(output, Recorder(), output.already_rendered(resave=False), 2, lambda: None)
    with open(output.samples_file, "a") as samples:
        samples.write('{"sample": 2, "ima')
    assert output.already_rendered(resave=False) == 2
    create = Recorder()
    _run(output, create)
    assert create.created == [2, 3, 4]
    assert [record["sample"] for record in _records(output)] == list(range(TOTAL))


# =================
# `DatasetOutput`
# =================
def test_config_changed_is_false_without_a_manifest(tmp_path: Path) -> None:
    assert not DatasetOutput(tmp_path).config_changed({"seed": 1})


def test_config_changed_compares_against_the_written_manifest(tmp_path: Path) -> None:
    output = DatasetOutput(tmp_path / "dataset")
    output.write_manifest({"seed": 1, "range": [0.0, 1.0]})
    assert not output.config_changed({"seed": 1, "range": [0.0, 1.0]})
    assert output.config_changed({"seed": 2, "range": [0.0, 1.0]})


def test_model_output_lives_in_a_directory_named_after_the_model(tmp_path: Path) -> None:
    assert DatasetOutput(tmp_path).model("6209").directory == tmp_path / "6209"
