from __future__ import annotations

import pytest

from common.exceptions import reraise_as


class Survivable(Exception): ...


# ============
# `reraise_as`
# ============
def test_reraise_as_turns_any_exception_into_the_given_error_keeping_the_cause() -> None:
    cause = KeyError("missing")

    @reraise_as(Survivable)
    def load() -> str:
        raise cause

    with pytest.raises(Survivable) as excinfo:
        load()
    assert excinfo.value.__cause__ is cause
