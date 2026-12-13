from __future__ import annotations

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Self

import jwt
from pydantic import SecretStr
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from microservice.database import Installation, RefreshToken
from microservice.settings import AuthSettings


@dataclass(frozen=True)
class TokenBundle:
    installation_id: uuid.UUID
    access_token: SecretStr
    refresh_token: RefreshToken

    raw_refresh: str


def _sha256(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


@dataclass(frozen=True)
class TokenIssuer:
    secret: SecretStr
    signing_algo: str
    access_ttl: timedelta
    refresh_ttl: timedelta

    @classmethod
    def from_settings(cls, s: AuthSettings) -> Self:
        return cls(s.jwt_secret, s.algorithm, s.access_ttl, s.refresh_ttl)

    def issue(self, installation_id: uuid.UUID, timestamp: datetime) -> TokenBundle:
        claims = {"sub": str(installation_id), "iat": timestamp, "exp": timestamp + self.access_ttl}
        access = jwt.encode(claims, self.secret.get_secret_value(), self.signing_algo)  # pyright: ignore[reportUnknownMemberType]
        secret = secrets.token_urlsafe(32)
        refresh = RefreshToken(
            installation_id=installation_id,
            token_hash=_sha256(secret),
            created_at=timestamp,
            expires_at=timestamp + self.refresh_ttl,
        )
        return TokenBundle(
            access_token=SecretStr(access),
            installation_id=installation_id,
            refresh_token=refresh,
            raw_refresh=secret,
        )

    def verify(self, access_token: str) -> uuid.UUID | None:
        try:
            claims = jwt.decode(  # pyright: ignore[reportUnknownMemberType]
                access_token,
                self.secret.get_secret_value(),
                algorithms=[self.signing_algo],
                options={"require": ["sub", "iat", "exp"]},
            )
            return uuid.UUID(claims["sub"])
        except jwt.PyJWTError, ValueError:
            return None


@dataclass(frozen=True)
class JWTAuthService:
    issuer: TokenIssuer
    sessions: async_sessionmaker[AsyncSession]

    @classmethod
    def from_settings(cls, s: AuthSettings, sessions: async_sessionmaker[AsyncSession]) -> Self:
        return cls(TokenIssuer.from_settings(s), sessions)

    async def register(self, timestamp: datetime) -> TokenBundle:
        installation = Installation(id=uuid.uuid4(), created_at=timestamp)
        bundle = self.issuer.issue(installation.id, timestamp)
        async with self.sessions() as session, session.begin():
            session.add_all([installation, bundle.refresh_token])
        return bundle

    async def login(self, installation_id: uuid.UUID, timestamp: datetime) -> TokenBundle | None:
        async with self.sessions() as session, session.begin():
            stmt = select(Installation).where(Installation.id == installation_id)
            installation = await session.scalar(stmt)
            if installation is None:
                return None

            revoke_stmt = (
                update(RefreshToken)
                .where(RefreshToken.installation_id == installation_id, RefreshToken.revoked_at.is_(None))
                .values(revoked_at=timestamp)
            )
            await session.execute(revoke_stmt)

            bundle = self.issuer.issue(installation_id, timestamp)
            session.add(bundle.refresh_token)
            return bundle

    async def refresh(self, refresh_token: str, timestamp: datetime) -> TokenBundle | None:
        async with self.sessions() as session, session.begin():
            stmt = (
                select(RefreshToken)
                .where(RefreshToken.token_hash == _sha256(refresh_token), RefreshToken.revoked_at.is_(None))
                .with_for_update()
            )
            token = await session.scalar(stmt)
            if token is None:
                return None

            if token.rotated_at is not None:
                # Revoke all tokens assigned to given `installation_id` if rotated token is used.
                revoke_stmt = (
                    update(RefreshToken)
                    .where(RefreshToken.installation_id == token.installation_id, RefreshToken.revoked_at.is_(None))
                    .values(revoked_at=timestamp)
                )
                await session.execute(revoke_stmt)
                return None

            if token.expires_at <= timestamp:
                return None

            token.rotated_at = timestamp
            bundle = self.issuer.issue(token.installation_id, timestamp)
            session.add(bundle.refresh_token)
            return bundle

    def verify(self, access_token: str) -> uuid.UUID | None:
        return self.issuer.verify(access_token)
