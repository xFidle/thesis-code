from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from renderer.blender_runtime_utils import blender_version
from renderer.exceptions import BlenderError

BLENDER = Path("/opt/blender-4.5.14/blender")


def _completed(stdout: str = "", returncode: int = 0) -> Callable[..., subprocess.CompletedProcess[str]]:
    def run(args: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, returncode, stdout=stdout, stderr="")

    return run


@pytest.mark.parametrize(
    ("stdout", "expected"),
    [
        ("Blender 4.5.14 LTS\n\tbuild date: 2026-09-15\n", "4.5.14"),
        ("Blender 4.2.1\n", "4.2.1"),
        ("Blender 5.2\n", "5.2"),
        ("AL lib: (WW) alc_initconfig: startup failed\nBlender 4.2.1\n", "4.2.1"),
    ],
)
def test_reports_the_version_the_executable_prints(monkeypatch: pytest.MonkeyPatch, stdout: str, expected: str) -> None:
    monkeypatch.setattr(subprocess, "run", _completed(stdout))
    assert blender_version(BLENDER) == expected


def test_unparseable_output_raises_blender_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", _completed("not a version at all\n"))
    with pytest.raises(BlenderError):
        blender_version(BLENDER)


def test_non_zero_exit_raises_blender_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", _completed("Blender 4.2.1\n", returncode=1))
    with pytest.raises(BlenderError):
        blender_version(BLENDER)


@pytest.mark.parametrize("error", [FileNotFoundError, PermissionError])
def test_unrunnable_executable_raises_blender_error(monkeypatch: pytest.MonkeyPatch, error: type[Exception]) -> None:
    def run(*_: Any, **__: Any) -> subprocess.CompletedProcess[str]:
        raise error("no")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(BlenderError):
        blender_version(BLENDER)


def test_the_executable_is_asked_once_per_path(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def run(args: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout="Blender 4.2.1\n", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    assert blender_version(BLENDER) == blender_version(BLENDER)
    assert len(calls) == 1
