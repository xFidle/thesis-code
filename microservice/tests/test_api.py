import uuid
from collections.abc import AsyncGenerator
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from microservice.app import create_app
from microservice.auth import TokenConfig, issue_access_token
from microservice.db import init_db
from microservice.model import InvalidImageError

CONFIG = TokenConfig(secret="s" * 64, access_ttl=timedelta(minutes=15), refresh_ttl=timedelta(days=30))


class RejectingModel:
    def embed(self, _: list[bytes]) -> list[object]:
        raise InvalidImageError(0)


@pytest.fixture
async def client(postgres_url: str) -> AsyncGenerator[httpx.AsyncClient]:
    engine = create_async_engine(postgres_url)
    await init_db(engine)
    app = create_app()
    app.state.sessions = async_sessionmaker(engine, expire_on_commit=False)
    app.state.auth = CONFIG
    app.state.model = RejectingModel()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        yield client
    await engine.dispose()


def _assert_unauthorized(response: httpx.Response) -> None:
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


def _access_token(config: TokenConfig, issued: datetime | None = None) -> str:
    return issue_access_token(config, uuid.uuid4(), issued or datetime.now(UTC))


def _photo() -> dict[str, tuple[str, bytes]]:
    return {"photo": ("x.jpg", b"not an image")}


async def test_anonymous_returns_oauth2_token_pair(client: httpx.AsyncClient) -> None:
    response = await client.post("/auth/anonymous")

    assert response.status_code == 200
    body = response.json()
    assert body.keys() == {"access_token", "refresh_token", "token_type", "expires_in", "installation_id"}
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == 900
    uuid.UUID(body["installation_id"])


async def test_refresh_rotates_and_rejects_reuse(client: httpx.AsyncClient) -> None:
    first = (await client.post("/auth/anonymous")).json()

    response = await client.post("/auth/refresh", json={"refresh_token": first["refresh_token"]})
    assert response.status_code == 200
    assert response.json()["installation_id"] == first["installation_id"]

    _assert_unauthorized(await client.post("/auth/refresh", json={"refresh_token": first["refresh_token"]}))


async def test_predict_accepts_access_token_from_anonymous(client: httpx.AsyncClient) -> None:
    tokens = (await client.post("/auth/anonymous")).json()

    response = await client.post("/predict", files=_photo(), headers={"Authorization": f"Bearer {tokens['access_token']}"})

    assert response.status_code == 400  # past auth, rejected by the (fake) model


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "garbage"},
        {"Authorization": "Bearer garbage"},
        {"Authorization": f"Bearer {_access_token(replace(CONFIG, secret='x' * 64))}"},
        {"Authorization": f"Bearer {_access_token(CONFIG, issued=datetime.now(UTC) - timedelta(hours=1))}"},
    ],
    ids=["missing", "not-bearer", "malformed", "foreign-secret", "expired"],
)
async def test_predict_rejects_requests_without_valid_access_token(client: httpx.AsyncClient, headers: dict[str, str]) -> None:
    _assert_unauthorized(await client.post("/predict", files=_photo(), headers=headers))


async def test_health_is_public(client: httpx.AsyncClient) -> None:
    assert (await client.get("/health")).status_code == 200
