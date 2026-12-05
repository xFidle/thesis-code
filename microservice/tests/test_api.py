import uuid
from collections.abc import AsyncGenerator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from http import HTTPStatus

import httpx
import pytest
from pydantic import SecretStr
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from microservice.app import app
from microservice.auth import JWTAuthService
from microservice.database import init_db
from microservice.limiter import limiter
from microservice.prediction import PredictionService
from tests.helpers import ISSUER, FakeModel, FakeStorage, unit


@pytest.fixture
def model() -> FakeModel:
    return FakeModel(unit(1, 0))


@pytest.fixture
def storage() -> FakeStorage:
    return FakeStorage()


@pytest.fixture
async def client(
    postgres_url: str, model: FakeModel, storage: FakeStorage, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[httpx.AsyncClient]:
    engine = create_async_engine(postgres_url)
    await init_db(engine)
    monkeypatch.setattr(limiter, "enabled", False)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    app.state.auth_service = JWTAuthService(ISSUER, sessions)
    app.state.prediction_service = PredictionService(model, storage, sessions)  # pyright: ignore[reportArgumentType]
    app.state.limiter = Limiter(key_func=get_remote_address)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        yield client
    await engine.dispose()


def _access_token(secret: str = "s" * 64, issued: datetime | None = None) -> str:
    issuer = replace(ISSUER, secret=SecretStr(secret))
    return issuer.issue(uuid.uuid4(), issued or datetime.now(UTC)).access_token.get_secret_value()


def _photo() -> dict[str, tuple[str, bytes]]:
    return {"photo": ("x.jpg", b"image bytes")}


async def _bearer(client: httpx.AsyncClient) -> dict[str, str]:
    tokens = (await client.get("/auth/anonymous")).json()
    return {"Authorization": f"Bearer {tokens['access_token']}"}


async def test_anonymous_returns_token_pair(client: httpx.AsyncClient) -> None:
    response = await client.get("/auth/anonymous")
    assert response.status_code == HTTPStatus.OK
    body = response.json()
    assert body.keys() == {"access_token", "refresh_token"}
    assert ISSUER.verify(body["access_token"]) is not None


async def test_refresh_rotates_and_rejects_reuse(client: httpx.AsyncClient) -> None:
    anonymous = await client.get("/auth/anonymous")
    json_anonymous = anonymous.json()
    refresh = await client.post("/auth/refresh", json={"refresh_token": json_anonymous["refresh_token"]})
    json_refresh = refresh.json()
    assert refresh.status_code == HTTPStatus.OK
    assert ISSUER.verify(json_anonymous["access_token"]) == ISSUER.verify(json_refresh["access_token"])

    second_refresh = await client.post("/auth/refresh", json={"refresh_token": json_anonymous["refresh_token"]})
    assert second_refresh.status_code == HTTPStatus.UNAUTHORIZED
    assert second_refresh.headers["WWW-Authenticate"] == "Bearer"


async def test_predict_returns_predictions_and_stores_upload(client: httpx.AsyncClient, storage: FakeStorage) -> None:
    response = await client.post("/prediction/", files=_photo(), headers=await _bearer(client))
    assert response.status_code == HTTPStatus.OK
    assert isinstance(response.json(), list)
    ((key, data),) = storage.puts
    assert key.endswith(".jpg")
    assert data == b"image bytes"


async def test_predict_rejects_undecodable_image(client: httpx.AsyncClient, model: FakeModel) -> None:
    model.embedding = None
    response = await client.post("/prediction/", files=_photo(), headers=await _bearer(client))
    assert response.status_code == HTTPStatus.BAD_REQUEST


async def test_predict_rejects_non_positive_k(client: httpx.AsyncClient) -> None:
    response = await client.post("/prediction/", params={"k": 0}, files=_photo(), headers=await _bearer(client))
    assert response.status_code == HTTPStatus.UNPROCESSABLE_CONTENT


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "garbage"},
        {"Authorization": "Bearer garbage"},
        {"Authorization": f"Bearer {_access_token(secret='x' * 64)}"},
        {"Authorization": f"Bearer {_access_token(issued=datetime.now(UTC) - timedelta(hours=1))}"},
    ],
    ids=["missing", "not-bearer", "malformed", "foreign-secret", "expired"],
)
async def test_predict_rejects_requests_without_valid_access_token(
    client: httpx.AsyncClient, storage: FakeStorage, headers: dict[str, str]
) -> None:
    response = await client.post("/prediction/", files=_photo(), headers=headers)
    assert response.status_code == HTTPStatus.UNAUTHORIZED
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert storage.puts == []
