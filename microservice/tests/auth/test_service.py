import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from microservice.auth import JWTAuthService, TokenIssuer
from microservice.database import Installation, RefreshToken

NOW = datetime.now(UTC).replace(microsecond=0)


@pytest.fixture
def service(issuer: TokenIssuer, sessions: async_sessionmaker[AsyncSession]) -> JWTAuthService:
    return JWTAuthService(issuer, sessions)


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


async def test_refresh_token_is_valid_until_its_ttl(service: JWTAuthService, issuer: TokenIssuer) -> None:
    bundle = await service.register(NOW)
    assert await service.refresh(bundle.raw_refresh, NOW + issuer.refresh_ttl - timedelta(seconds=1)) is not None


async def test_expired_refresh_token_is_rejected_without_revoking(
    service: JWTAuthService, issuer: TokenIssuer, session: AsyncSession
) -> None:
    bundle = await service.register(NOW)
    assert await service.refresh(bundle.raw_refresh, NOW + issuer.refresh_ttl) is None
    installation_id = bundle.refresh_token.installation_id
    revoked = await session.scalars(select(RefreshToken.revoked_at).where(RefreshToken.installation_id == installation_id))
    assert list(revoked) == [None]


async def test_login_issues_tokens_for_existing_installation(service: JWTAuthService) -> None:
    registered = await service.register(NOW)
    logged_in = await service.login(registered.installation_id, NOW)
    assert logged_in is not None
    assert logged_in.installation_id == registered.installation_id
    assert service.verify(logged_in.access_token.get_secret_value()) == registered.installation_id
    assert await service.refresh(logged_in.raw_refresh, NOW) is not None


async def test_login_rejects_unknown_installation(service: JWTAuthService) -> None:
    assert await service.login(uuid.uuid4(), NOW) is None


async def test_login_revokes_previous_refresh_tokens(service: JWTAuthService) -> None:
    registered = await service.register(NOW)
    await service.login(registered.installation_id, NOW)
    assert await service.refresh(registered.raw_refresh, NOW) is None


async def test_login_does_not_affect_other_installations(service: JWTAuthService) -> None:
    target = await service.register(NOW)
    bystander = await service.register(NOW)
    await service.login(target.installation_id, NOW)
    assert await service.refresh(bystander.raw_refresh, NOW) is not None
