from __future__ import annotations

import pytest

from scraping.exceptions import (
    HTMLError,
    HTMLMalformedError,
    HTMLNodeNotFound,
    HTMLTextFormatError,
)
from tests.scraping.conftest import TagFactory


# ===========
# `HTMLError`
# ===========
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(HTMLNodeNotFound(None, "a.title"), "nodes existance"),
        pytest.param(HTMLMalformedError("no parent row"), "nodes relations"),
        pytest.param(HTMLTextFormatError("cannot parse id"), "text format"),
    ],
    ids=["node-not-found", "malformed", "text-format"],
)
def test_error_names_the_violated_assumption_in_plain_words(error: HTMLError, expected: str) -> None:
    assert str(error).startswith(f"Assumptions about HTML {expected} were not met: ")


# =====================
# `HTMLNodeNotFound`
# =====================
def test_node_not_found_without_a_scope_points_at_the_whole_document() -> None:
    assert str(HTMLNodeNotFound(None, "a.title")).endswith("'a.title' not found in HTML")


@pytest.mark.parametrize(
    ("scope", "expected"),
    [
        pytest.param('<div id="main" class="wide">', "div#main"),
        pytest.param('<div class="row wide">', "div.row.wide"),
        pytest.param("<div>", "div"),
    ],
    ids=["with-id", "with-classes", "bare"],
)
def test_node_not_found_describes_the_scope_it_searched(scope: str, expected: str, tag: TagFactory) -> None:
    assert str(HTMLNodeNotFound(tag(scope), "a.title")).endswith(f"'a.title' not found under {expected}")
