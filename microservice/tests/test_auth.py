import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from microservice.auth import JWTAuthService
from microservice.database import Installation, RefreshToken
from tests.helpers import ISSUER

# access tokens are verified against the wall clock, so timestamps stay close to it
NOW = datetime.now(UTC).replace(microsecond=0)


@pytest.fixture
def service(sessions: async_sessionmaker[AsyncSession]) -> JWTAuthService:
    return JWTAuthService(ISSUER, sessions)


def test_issued_access_token_verifies_to_its_installation() -> None:
    installation_id = uuid.uuid4()
    bundle = ISSUER.issue(installation_id, NOW)
    assert ISSUER.verify(bundle.access_token.get_secret_value()) == installation_id


def test_expired_access_token_is_rejected() -> None:
    bundle = ISSUER.issue(uuid.uuid4(), NOW - ISSUER.access_ttl - timedelta(seconds=1))
    assert ISSUER.verify(bundle.access_token.get_secret_value()) is None


def _sign(secret: str = ISSUER.secret.get_secret_value(), algorithm: str = "HS256", **overrides: object) -> str:
    claims: dict[str, object] = {"sub": str(uuid.uuid4()), "iat": NOW, "exp": NOW + timedelta(hours=1)}
    claims.update(overrides)
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, secret, algorithm)  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize(
    "token",
    [
        "garbage",
        _sign(secret="x" * 64),
        _sign(sub="not-a-uuid"),
        _sign(sub=None),
        _sign(exp=None),
        _sign(algorithm="HS512"),
    ],
    ids=["garbage", "foreign-secret", "bad-sub", "no-sub", "no-exp", "other-alg"],
)
def test_invalid_access_tokens_are_rejected(token: str) -> None:
    assert ISSUER.verify(token) is None


def test_issuer_with_other_secret_rejects_token() -> None:
    other = replace(ISSUER, secret=SecretStr("x" * 64))
    bundle = ISSUER.issue(uuid.uuid4(), NOW)
    assert other.verify(bundle.access_token.get_secret_value()) is None


async def test_register_stores_installation_and_only_hash_of_refresh_token(
    service: JWTAuthService, session: AsyncSession
) -> None:
    bundle = await service.register(NOW)
    installation_id = bundle.refresh_token.installation_id
    stored = await session.scalar(select(RefreshToken).where(RefreshToken.installation_id == installation_id))
    assert await session.get(Installation, installation_id) is not None
    assert stored is not None
    assert stored.token_hash != bundle.raw_refresh


async def test_refresh_returns_new_pair_for_same_installation(service: JWTAuthService) -> None:
    issued = await service.register(NOW)
    refreshed = await service.refresh(issued.raw_refresh, NOW + timedelta(minutes=20))
    assert refreshed is not None
    assert refreshed.refresh_token.installation_id == issued.refresh_token.installation_id
    assert refreshed.raw_refresh != issued.raw_refresh


async def test_reusing_rotated_token_revokes_whole_installation(service: JWTAuthService) -> None:
    first = await service.register(NOW)
    second = await service.refresh(first.raw_refresh, NOW)
    assert second is not None
    assert await service.refresh(first.raw_refresh, NOW) is None
    assert await service.refresh(second.raw_refresh, NOW) is None


async def test_reuse_does_not_affect_other_installations(service: JWTAuthService) -> None:
    victim = await service.register(NOW)
    bystander = await service.register(NOW)
    await service.refresh(victim.raw_refresh, NOW)
    assert await service.refresh(victim.raw_refresh, NOW) is None
    assert await service.refresh(bystander.raw_refresh, NOW) is not None


async def test_unknown_refresh_token_is_rejected(service: JWTAuthService) -> None:
    assert await service.refresh("not-a-token", NOW) is None


async def test_refresh_token_is_valid_until_its_ttl(service: JWTAuthService) -> None:
    bundle = await service.register(NOW)
    assert await service.refresh(bundle.raw_refresh, NOW + ISSUER.refresh_ttl - timedelta(seconds=1)) is not None


async def test_expired_refresh_token_is_rejected_without_revoking(service: JWTAuthService, session: AsyncSession) -> None:
    bundle = await service.register(NOW)
    assert await service.refresh(bundle.raw_refresh, NOW + ISSUER.refresh_ttl) is None
    installation_id = bundle.refresh_token.installation_id
    revoked = await session.scalars(select(RefreshToken.revoked_at).where(RefreshToken.installation_id == installation_id))
    assert list(revoked) == [None]
