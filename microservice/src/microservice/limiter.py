from __future__ import annotations

from collections.abc import Callable
from typing import cast

from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)


def rate_limit[F: Callable[..., object]](limit_value: str) -> Callable[[F], F]:
    decorator = limiter.limit(limit_value)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return cast("Callable[[F], F]", decorator)
