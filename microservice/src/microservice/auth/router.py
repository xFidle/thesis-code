from __future__ import annotations

import uuid
from datetime import UTC, datetime
from http import HTTPStatus
from typing import Annotated, Self

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from microservice.auth.service import JWTAuthService, TokenBundle
from microservice.limiter import rate_limit


class AuthorizationError(HTTPException):
    def __init__(self) -> None:
        super().__init__(HTTPStatus.UNAUTHORIZED, "Invalid or expired token", headers={"WWW-Authenticate": "Bearer"})


def get_auth_service(request: Request) -> JWTAuthService:
    return request.app.state.auth_service


def get_current_timestamp(request: Request) -> datetime:
    return datetime.now(tz=UTC)


def current_installation(
    svc: AuthService,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))],
) -> uuid.UUID:
    installation_id = svc.verify(credentials.credentials) if credentials is not None else None
    if installation_id is None:
        raise AuthorizationError
    return installation_id


type AuthService = Annotated[JWTAuthService, Depends(get_auth_service)]
type Timestamp = Annotated[datetime, Depends(get_current_timestamp)]
type CurrentInstallation = Annotated[uuid.UUID, Depends(current_installation)]


class TokenResponse(BaseModel):
    installation_id: str
    access_token: str
    refresh_token: str

    @classmethod
    def from_bundle(cls, bundle: TokenBundle) -> Self:
        return cls(
            installation_id=str(bundle.installation_id),
            access_token=bundle.access_token.get_secret_value(),
            refresh_token=bundle.raw_refresh,
        )


router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/anonymous")
@rate_limit("1/minute")
async def anonymous(request: Request, svc: AuthService, now: Timestamp) -> TokenResponse:
    bundle = await svc.register(now)
    return TokenResponse.from_bundle(bundle)


class LoginRequest(BaseModel):
    installation_id: uuid.UUID


@router.post("/login")
@rate_limit("3/minute")
async def login(request: Request, body: LoginRequest, svc: AuthService, now: Timestamp) -> TokenResponse:
    bundle = await svc.login(body.installation_id, now)
    if bundle is None:
        raise AuthorizationError
    return TokenResponse.from_bundle(bundle)


class RefreshRequest(BaseModel):
    refresh_token: str


@router.post("/refresh")
@rate_limit("10/minute")
async def refresh(request: Request, body: RefreshRequest, svc: AuthService, now: Timestamp) -> TokenResponse:
    bundle = await svc.refresh(body.refresh_token, now)
    if bundle is None:
        raise AuthorizationError
    return TokenResponse.from_bundle(bundle)
