import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from microservice.auth import AuthError, TokenConfig, cleanup, issue_access_token, register, rotate, verify_access
from microservice.db import Installation, RefreshToken

NOW = datetime(2026, 1, 1, 12, tzinfo=UTC)
CONFIG = TokenConfig(secret="s" * 64, access_ttl=timedelta(minutes=15), refresh_ttl=timedelta(days=30))


async def test_refresh_returns_new_pair_for_same_installation(session: AsyncSession) -> None:
    issued = await register(session, CONFIG, NOW)

    refreshed = await rotate(session, CONFIG, issued.refresh_token, NOW + timedelta(minutes=20))

    assert refreshed.installation_id == issued.installation_id
    assert refreshed.refresh_token != issued.refresh_token
    assert verify_access(CONFIG, refreshed.access_token, NOW + timedelta(minutes=20)) == issued.installation_id


async def test_reusing_rotated_token_revokes_whole_installation(session: AsyncSession) -> None:
    first = await register(session, CONFIG, NOW)
    second = await rotate(session, CONFIG, first.refresh_token, NOW)

    with pytest.raises(AuthError):
        await rotate(session, CONFIG, first.refresh_token, NOW)
    with pytest.raises(AuthError):
        await rotate(session, CONFIG, second.refresh_token, NOW)


def test_access_token_is_valid_until_its_ttl() -> None:
    installation_id = uuid.uuid4()
    token = issue_access_token(CONFIG, installation_id, NOW)

    assert verify_access(CONFIG, token, NOW + CONFIG.access_ttl - timedelta(seconds=1)) == installation_id
    with pytest.raises(AuthError):
        verify_access(CONFIG, token, NOW + CONFIG.access_ttl)


def _sign(secret: str = CONFIG.secret, algorithm: str = "HS256", **overrides: object) -> str:
    claims: dict[str, object] = {"sub": str(uuid.uuid4()), "iat": NOW, "exp": NOW + timedelta(hours=1), "type": "access"}
    claims.update(overrides)
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, secret, algorithm)  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize(
    "token",
    [
        "garbage",
        _sign(secret="x" * 64),
        _sign(type="refresh"),
        _sign(sub="not-a-uuid"),
        _sign(exp=None),
        _sign(algorithm="HS512"),
    ],
    ids=["garbage", "foreign-secret", "wrong-type", "bad-sub", "no-exp", "other-alg"],
)
def test_invalid_access_tokens_are_rejected(token: str) -> None:
    with pytest.raises(AuthError):
        verify_access(CONFIG, token, NOW)


async def test_unknown_refresh_token_is_rejected(session: AsyncSession) -> None:
    with pytest.raises(AuthError):
        await rotate(session, CONFIG, "not-a-token", NOW)


async def test_refresh_token_is_valid_until_its_ttl(session: AsyncSession) -> None:
    pair = await register(session, CONFIG, NOW)

    assert await rotate(session, CONFIG, pair.refresh_token, NOW + CONFIG.refresh_ttl - timedelta(seconds=1))


async def test_expired_refresh_token_is_rejected_without_revoking(session: AsyncSession) -> None:
    pair = await register(session, CONFIG, NOW)

    with pytest.raises(AuthError):
        await rotate(session, CONFIG, pair.refresh_token, NOW + CONFIG.refresh_ttl)

    revoked = await session.scalars(select(RefreshToken.revoked_at).where(RefreshToken.installation_id == pair.installation_id))
    assert list(revoked) == [None]


async def test_reuse_does_not_affect_other_installations(session: AsyncSession) -> None:
    victim = await register(session, CONFIG, NOW)
    bystander = await register(session, CONFIG, NOW)
    await rotate(session, CONFIG, victim.refresh_token, NOW)

    with pytest.raises(AuthError):
        await rotate(session, CONFIG, victim.refresh_token, NOW)

    assert (await rotate(session, CONFIG, bystander.refresh_token, NOW)).installation_id == bystander.installation_id


async def test_cleanup_removes_expired_tokens_and_dead_installations(session: AsyncSession) -> None:
    dead = await register(session, CONFIG, NOW)
    alive = await register(session, CONFIG, NOW)
    later = NOW + CONFIG.refresh_ttl - timedelta(days=1)
    current = await rotate(session, CONFIG, alive.refresh_token, later)

    await cleanup(session, NOW + CONFIG.refresh_ttl + timedelta(seconds=1))

    assert await session.get(Installation, dead.installation_id) is None
    assert await session.get(Installation, alive.installation_id) is not None
    assert await rotate(session, CONFIG, current.refresh_token, later)


async def test_cleanup_keeps_rotated_tokens_until_expiry_so_reuse_is_still_detected(session: AsyncSession) -> None:
    first = await register(session, CONFIG, NOW)
    second = await rotate(session, CONFIG, first.refresh_token, NOW)

    await cleanup(session, NOW + timedelta(days=1))

    with pytest.raises(AuthError):
        await rotate(session, CONFIG, first.refresh_token, NOW + timedelta(days=1))
    with pytest.raises(AuthError):
        await rotate(session, CONFIG, second.refresh_token, NOW + timedelta(days=1))
