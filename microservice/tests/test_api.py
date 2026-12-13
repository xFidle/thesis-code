import uuid
from collections.abc import AsyncGenerator, Callable
from http import HTTPStatus
from unittest.mock import ANY

import httpx
import pytest
from pydantic import SecretStr
from pytest_mock import MockerFixture, MockType

from microservice.app import create_app
from microservice.auth import JWTAuthService
from microservice.auth.router import get_auth_service
from microservice.auth.service import TokenBundle
from microservice.bricklink import ItemInfo
from microservice.database import ImageEmbedding, RefreshToken, Source
from microservice.limiter import limiter
from microservice.prediction import PredictionService
from microservice.prediction.index import ImageIndex, Prediction
from microservice.prediction.model import InvalidImageError
from microservice.prediction.router import get_image_index, get_prediction_service
from microservice.prediction.service import Match, PredictionResult

INSTALLATION = uuid.uuid4()
TOKEN = "valid-token"
BEARER = {"Authorization": f"Bearer {TOKEN}"}
BUNDLE = TokenBundle(
    installation_id=INSTALLATION, access_token=SecretStr("access"), refresh_token=RefreshToken(), raw_refresh="refresh"
)
TOKEN_PAIR = {"installation_id": str(INSTALLATION), "access_token": "access", "refresh_token": "refresh"}


def upload(label: str | None = None) -> ImageEmbedding:
    return ImageEmbedding(id=uuid.uuid4(), installation_id=INSTALLATION, label=label, source=Source.UPLOADED, uri="u")


def photo() -> dict[str, tuple[str, bytes]]:
    return {"photo": ("x.jpg", b"image bytes")}


@pytest.fixture
def auth(mocker: MockerFixture) -> MockType:
    def verify(token: str) -> uuid.UUID | None:
        return INSTALLATION if token == TOKEN else None

    auth = mocker.create_autospec(JWTAuthService, instance=True)
    auth.verify.side_effect = verify
    return auth


@pytest.fixture
def predictions(mocker: MockerFixture) -> MockType:
    return mocker.create_autospec(PredictionService, instance=True)


@pytest.fixture
def index(mocker: MockerFixture) -> MockType:
    return mocker.create_autospec(ImageIndex, instance=True)


@pytest.fixture
async def client(
    auth: MockType, predictions: MockType, index: MockType, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[httpx.AsyncClient]:
    monkeypatch.setattr(limiter, "enabled", False)
    app = create_app()
    app.state.limiter = limiter
    app.dependency_overrides[get_auth_service] = lambda: auth
    app.dependency_overrides[get_prediction_service] = lambda: predictions
    app.dependency_overrides[get_image_index] = lambda: index
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        yield client


async def test_anonymous_returns_token_pair(client: httpx.AsyncClient, auth: MockType) -> None:
    auth.register.return_value = BUNDLE
    response = await client.get("/auth/anonymous")
    assert response.status_code == HTTPStatus.OK
    assert response.json() == TOKEN_PAIR


async def test_login_returns_token_pair(client: httpx.AsyncClient, auth: MockType) -> None:
    auth.login.return_value = BUNDLE
    response = await client.post("/auth/login", json={"installation_id": str(INSTALLATION)})
    assert response.status_code == HTTPStatus.OK
    assert response.json() == TOKEN_PAIR
    auth.login.assert_awaited_once_with(INSTALLATION, ANY)


async def test_login_rejects_unknown_installation(client: httpx.AsyncClient, auth: MockType) -> None:
    auth.login.return_value = None
    response = await client.post("/auth/login", json={"installation_id": str(uuid.uuid4())})
    assert response.status_code == HTTPStatus.UNAUTHORIZED
    assert response.headers["WWW-Authenticate"] == "Bearer"


async def test_login_rejects_malformed_installation_id(client: httpx.AsyncClient, auth: MockType) -> None:
    response = await client.post("/auth/login", json={"installation_id": "not-a-uuid"})
    assert response.status_code == HTTPStatus.UNPROCESSABLE_CONTENT
    auth.login.assert_not_awaited()


async def test_refresh_returns_rotated_pair(client: httpx.AsyncClient, auth: MockType) -> None:
    auth.refresh.return_value = BUNDLE
    response = await client.post("/auth/refresh", json={"refresh_token": "old"})
    assert response.status_code == HTTPStatus.OK
    assert response.json() == TOKEN_PAIR
    auth.refresh.assert_awaited_once_with("old", ANY)


async def test_refresh_rejects_unknown_token(client: httpx.AsyncClient, auth: MockType) -> None:
    auth.refresh.return_value = None
    response = await client.post("/auth/refresh", json={"refresh_token": "old"})
    assert response.status_code == HTTPStatus.UNAUTHORIZED
    assert response.headers["WWW-Authenticate"] == "Bearer"


async def test_predict_returns_upload_and_matches(
    client: httpx.AsyncClient, predictions: MockType, item_info: Callable[[str], ItemInfo]
) -> None:
    image = upload()
    predictions.predict.return_value = PredictionResult(
        upload=image,
        matches=[Match(Prediction("4483", 0.9), item_info("4483-1")), Match(Prediction("4501_2", 0.5), None)],
    )
    response = await client.post("/prediction/", params={"k": 2}, files=photo(), headers=BEARER)

    assert response.status_code == HTTPStatus.OK
    body = response.json()
    assert body["image"] == {"id": str(image.id), "installation_id": str(INSTALLATION), "label": None, "source": "UPLOADED"}
    assert [p["prediction"] for p in body["predictions"]] == [
        {"label": "4483", "similarity": 0.9},
        {"label": "4501_2", "similarity": 0.5},
    ]
    assert [p["bricklink"] and p["bricklink"]["set"]["no"] for p in body["predictions"]] == ["4483-1", None]
    predictions.predict.assert_awaited_once_with(INSTALLATION, b"image bytes", ".jpg", 2)


async def test_predict_rejects_undecodable_image(client: httpx.AsyncClient, predictions: MockType) -> None:
    predictions.predict.side_effect = InvalidImageError
    response = await client.post("/prediction/", files=photo(), headers=BEARER)
    assert response.status_code == HTTPStatus.BAD_REQUEST


async def test_predict_rejects_non_positive_k(client: httpx.AsyncClient, predictions: MockType) -> None:
    response = await client.post("/prediction/", params={"k": 0}, files=photo(), headers=BEARER)
    assert response.status_code == HTTPStatus.UNPROCESSABLE_CONTENT
    predictions.predict.assert_not_awaited()


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "garbage"},
        {"Authorization": "Bearer wrong-token"},
    ],
    ids=["missing", "not-bearer", "invalid"],
)
async def test_predict_requires_valid_access_token(
    client: httpx.AsyncClient, predictions: MockType, headers: dict[str, str]
) -> None:
    response = await client.post("/prediction/", files=photo(), headers=headers)
    assert response.status_code == HTTPStatus.UNAUTHORIZED
    assert response.headers["WWW-Authenticate"] == "Bearer"
    predictions.predict.assert_not_awaited()


async def test_label_sets_label_of_image(client: httpx.AsyncClient, index: MockType) -> None:
    image = upload(label="4483")
    index.set_label.return_value = image
    response = await client.patch("/prediction/label", json={"id": str(image.id), "label": "4483"}, headers=BEARER)
    assert response.status_code == HTTPStatus.OK
    assert response.json()["label"] == "4483"
    index.set_label.assert_awaited_once_with(image.id, "4483")


@pytest.mark.parametrize("label", ["abc", "4483-1", "4483_"])
async def test_label_rejects_malformed_label(client: httpx.AsyncClient, index: MockType, label: str) -> None:
    response = await client.patch("/prediction/label", json={"id": str(uuid.uuid4()), "label": label}, headers=BEARER)
    assert response.status_code == HTTPStatus.UNPROCESSABLE_CONTENT
    index.set_label.assert_not_awaited()
