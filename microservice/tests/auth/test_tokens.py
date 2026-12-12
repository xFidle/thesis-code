import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from pydantic import SecretStr

from microservice.auth import TokenIssuer

NOW = datetime.now(UTC).replace(microsecond=0)


def sign(issuer: TokenIssuer, *, secret: str | None = None, algorithm: str | None = None, **claims: object) -> str:
    payload = {"sub": str(uuid.uuid4()), "iat": NOW, "exp": NOW + timedelta(hours=1)} | claims
    key = secret or issuer.secret.get_secret_value()
    return jwt.encode({k: v for k, v in payload.items() if v is not None}, key, algorithm or issuer.signing_algo)  # pyright: ignore[reportUnknownMemberType]


def test_issued_access_token_verifies_to_its_installation(issuer: TokenIssuer) -> None:
    installation_id = uuid.uuid4()
    bundle = issuer.issue(installation_id, NOW)
    assert issuer.verify(bundle.access_token.get_secret_value()) == installation_id


def test_expired_access_token_is_rejected(issuer: TokenIssuer) -> None:
    bundle = issuer.issue(uuid.uuid4(), NOW - issuer.access_ttl - timedelta(seconds=1))
    assert issuer.verify(bundle.access_token.get_secret_value()) is None


def test_issuer_with_other_secret_rejects_token(issuer: TokenIssuer) -> None:
    other = replace(issuer, secret=SecretStr("x" * 64))
    bundle = issuer.issue(uuid.uuid4(), NOW)
    assert other.verify(bundle.access_token.get_secret_value()) is None


INVALID_TOKENS: dict[str, Callable[[TokenIssuer], str]] = {
    "garbage": lambda _: "garbage",
    "foreign-secret": lambda issuer: sign(issuer, secret="x" * 64),
    "bad-sub": lambda issuer: sign(issuer, sub="not-a-uuid"),
    "no-sub": lambda issuer: sign(issuer, sub=None),
    "no-exp": lambda issuer: sign(issuer, exp=None),
    "other-alg": lambda issuer: sign(issuer, algorithm="HS512"),
}


@pytest.mark.parametrize("token", INVALID_TOKENS.values(), ids=INVALID_TOKENS.keys())
def test_invalid_access_tokens_are_rejected(issuer: TokenIssuer, token: Callable[[TokenIssuer], str]) -> None:
    assert issuer.verify(token(issuer)) is None
