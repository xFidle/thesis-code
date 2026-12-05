from __future__ import annotations

import asyncio
import hashlib
import logging
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from http import HTTPStatus
from typing import Annotated, Literal

import jwt
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from sqlalchemy import delete, exists, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from microservice.db import Installation, RefreshToken

ALGORITHM = "HS256"

logger = logging.getLogger(__name__)


class AuthError(Exception):
    pass


@dataclass(frozen=True)
class TokenConfig:
    secret: str
    access_ttl: timedelta
    refresh_ttl: timedelta


@dataclass(frozen=True)
class TokenPair:
    access_token: str
    refresh_token: str
    expires_in: int
    installation_id: uuid.UUID


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def issue_access_token(config: TokenConfig, installation_id: uuid.UUID, now: datetime) -> str:
    claims = {"sub": str(installation_id), "iat": now, "exp": now + config.access_ttl, "type": "access"}
    return jwt.encode(claims, config.secret, algorithm=ALGORITHM)  # pyright: ignore[reportUnknownMemberType]


def verify_access(config: TokenConfig, token: str, now: datetime) -> uuid.UUID:
    try:
        claims = jwt.decode(  # pyright: ignore[reportUnknownMemberType]
            token,
            config.secret,
            algorithms=[ALGORITHM],
            options={"verify_exp": False, "verify_iat": False, "require": ["sub", "iat", "exp", "type"]},
        )
        if claims["type"] != "access" or claims["exp"] <= now.timestamp():
            raise AuthError
        return uuid.UUID(claims["sub"])
    except (jwt.PyJWTError, ValueError, TypeError) as e:
        raise AuthError from e


def _issue_pair(session: AsyncSession, config: TokenConfig, installation_id: uuid.UUID, now: datetime) -> TokenPair:
    refresh_token = secrets.token_urlsafe(32)
    session.add(
        RefreshToken(
            installation_id=installation_id,
            token_hash=_hash(refresh_token),
            created_at=now,
            expires_at=now + config.refresh_ttl,
        )
    )
    return TokenPair(
        access_token=issue_access_token(config, installation_id, now),
        refresh_token=refresh_token,
        expires_in=int(config.access_ttl.total_seconds()),
        installation_id=installation_id,
    )


async def register(session: AsyncSession, config: TokenConfig, now: datetime) -> TokenPair:
    installation = Installation(id=uuid.uuid4(), created_at=now)
    session.add(installation)
    await session.flush()
    pair = _issue_pair(session, config, installation.id, now)
    await session.commit()
    return pair


async def rotate(session: AsyncSession, config: TokenConfig, refresh_token: str, now: datetime) -> TokenPair:
    stmt = select(RefreshToken).where(RefreshToken.token_hash == _hash(refresh_token)).with_for_update()
    token = (await session.execute(stmt)).scalar_one_or_none()
    if token is None or token.revoked_at is not None or (token.rotated_at is None and token.expires_at <= now):
        await session.rollback()  # release the row lock
        raise AuthError
    if token.rotated_at is not None:
        await session.execute(
            update(RefreshToken)
            .where(RefreshToken.installation_id == token.installation_id, RefreshToken.revoked_at.is_(None))
            .values(revoked_at=now)
        )
        await session.commit()
        raise AuthError
    token.rotated_at = now
    pair = _issue_pair(session, config, token.installation_id, now)
    await session.commit()
    return pair


async def cleanup(session: AsyncSession, now: datetime) -> None:
    await session.execute(delete(RefreshToken).where(RefreshToken.expires_at < now))
    await session.execute(delete(Installation).where(~exists().where(RefreshToken.installation_id == Installation.id)))
    await session.commit()


def _seconds_until_next_midnight(now: datetime) -> float:
    midnight = datetime.combine(now.date() + timedelta(days=1), time(), tzinfo=UTC)
    return (midnight - now).total_seconds()


async def cleanup_daily(sessions: async_sessionmaker[AsyncSession]) -> None:
    while True:
        try:
            async with sessions() as session:
                await cleanup(session, _now())
        except Exception:
            logger.exception("Refresh token cleanup failed")
        await asyncio.sleep(_seconds_until_next_midnight(_now()))


def _now() -> datetime:
    return datetime.now(UTC)


def _unauthorized() -> HTTPException:
    return HTTPException(HTTPStatus.UNAUTHORIZED, "Invalid or expired token", headers={"WWW-Authenticate": "Bearer"})


_bearer = HTTPBearer(auto_error=False)


async def current_installation(
    request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]
) -> uuid.UUID:
    if credentials is None:
        raise _unauthorized()
    try:
        return verify_access(request.app.state.auth, credentials.credentials, _now())
    except AuthError as e:
        raise _unauthorized() from e


CurrentInstallation = Annotated[uuid.UUID, Depends(current_installation)]

router = APIRouter(prefix="/auth", tags=["auth"])


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    installation_id: uuid.UUID


class RefreshRequest(BaseModel):
    refresh_token: str


def _response(pair: TokenPair) -> TokenResponse:
    return TokenResponse(
        access_token=pair.access_token,
        refresh_token=pair.refresh_token,
        expires_in=pair.expires_in,
        installation_id=pair.installation_id,
    )


@router.post("/anonymous")
async def anonymous(request: Request) -> TokenResponse:
    state = request.app.state
    async with state.sessions() as session:
        return _response(await register(session, state.auth, _now()))


@router.post("/refresh")
async def refresh(request: Request, body: RefreshRequest) -> TokenResponse:
    state = request.app.state
    async with state.sessions() as session:
        try:
            return _response(await rotate(session, state.auth, body.refresh_token, _now()))
        except AuthError as e:
            raise _unauthorized() from e
