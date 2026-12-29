import uuid
from collections.abc import AsyncGenerator, Callable
from http import HTTPStatus
from unittest.mock import ANY

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr
from pytest_mock import MockerFixture, MockType

from microservice.app import create_app
from microservice.auth import JWTAuthService
from microservice.auth.router import get_auth_service
from microservice.auth.service import TokenBundle
from microservice.bricklink import BricklinkClient, BricklinkError, SetInfo
from microservice.bricklink.client import Cutout
from microservice.bricklink.router import get_bricklink_client
from microservice.database import ImageEmbedding, ImageSource, RefreshToken
from microservice.limiter import limiter
from microservice.prediction import PredictionService
from microservice.prediction.index import ImageIndex, Prediction, Quantiles
from microservice.prediction.model import InvalidImageError
from microservice.prediction.router import get_prediction_service
from microservice.prediction.service import SinglePredictionResult

INSTALLATION = uuid.uuid4()
TOKEN = "valid-token"
BEARER = {"Authorization": f"Bearer {TOKEN}"}
BUNDLE = TokenBundle(
    installation_id=INSTALLATION, access_token=SecretStr("access"), refresh_token=RefreshToken(), raw_refresh="refresh"
)
TOKEN_PAIR = {"installation_id": str(INSTALLATION), "access_token": "access", "refresh_token": "refresh"}


def upload(label: str | None = None) -> ImageEmbedding:
    return ImageEmbedding(id=uuid.uuid4(), installation_id=INSTALLATION, label=label, source=ImageSource.UPLOADED, uri="u")


SET_NO = "3305-1"
SOLD = {"currency_code": "USD", "avg": "20.0000", "min": "10.0000", "max": "30.0000", "quantity": 14}


def photos(*names: str) -> list[tuple[str, tuple[str, bytes]]]:
    return [("photos", (name, b"image bytes")) for name in names or ("x.jpg",)]


@pytest.fixture
def auth(mocker: MockerFixture) -> MockType:
    def verify(token: str) -> uuid.UUID | None:
        return INSTALLATION if token == TOKEN else None

    auth = mocker.create_autospec(JWTAuthService, instance=True)
    auth.verify.side_effect = verify
    return auth


@pytest.fixture
def predictions(mocker: MockerFixture) -> MockType:
    service = mocker.create_autospec(PredictionService, instance=True)
    service.index = mocker.create_autospec(ImageIndex, instance=True)
    return service


@pytest.fixture
def bricklink(mocker: MockerFixture) -> MockType:
    return mocker.create_autospec(BricklinkClient, instance=True)


@pytest.fixture
def app(auth: MockType, predictions: MockType, bricklink: MockType, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    monkeypatch.setattr(limiter, "enabled", False)
    app = create_app()
    app.state.limiter = limiter
    app.dependency_overrides[get_auth_service] = lambda: auth
    app.dependency_overrides[get_prediction_service] = lambda: predictions
    app.dependency_overrides[get_bricklink_client] = lambda: bricklink
    return app


@pytest.fixture
async def client(app: FastAPI) -> AsyncGenerator[httpx.AsyncClient]:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        yield client


async def test_anonymous_returns_token_pair(client: httpx.AsyncClient, auth: MockType) -> None:
    auth.register.return_value = BUNDLE
    response = await client.get("/auth/anonymous")
    assert response.status_code == HTTPStatus.OK
    assert response.json() == TOKEN_PAIR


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


async def test_predict_returns_upload_and_predictions_per_photo(
    client: httpx.AsyncClient, predictions: MockType, mocker: MockerFixture
) -> None:
    first, second = upload(), upload()
    predictions.predict.return_value = [
        SinglePredictionResult(
            upload=first,
            predictions=[
                Prediction("4483-1", "4483", 0.9, "/files/gallery/real/4483/0.jpg"),
                Prediction("4501-1", "4501_2", 0.5, "/files/gallery/real/4501_2/0.jpg"),
            ],
        ),
        SinglePredictionResult(upload=second, predictions=[]),
    ]
    predictions.index.calibration = mocker.Mock(quantiles=Quantiles(q10=0.4, q25=0.6))
    response = await client.post("/prediction/", files=photos("x.jpg", "y.png"), headers=BEARER)

    assert response.status_code == HTTPStatus.OK
    body = response.json()
    assert body["quantiles"] == {"q10": 0.4, "q25": 0.6}
    assert body["results"] == [
        {
            "image": {"id": str(first.id), "label": None, "source": "UPLOADED"},
            "predictions": [
                {"set_no": "4483-1", "label": "4483", "similarity": 0.9, "uri": "/files/gallery/real/4483/0.jpg"},
                {"set_no": "4501-1", "label": "4501_2", "similarity": 0.5, "uri": "/files/gallery/real/4501_2/0.jpg"},
            ],
        },
        {"image": {"id": str(second.id), "label": None, "source": "UPLOADED"}, "predictions": []},
    ]
    predictions.predict.assert_awaited_once_with(INSTALLATION, [b"image bytes", b"image bytes"], [".jpg", ".png"])


async def test_predict_rejects_photo_without_extension(client: httpx.AsyncClient, predictions: MockType) -> None:
    response = await client.post("/prediction/", files=photos("x"), headers=BEARER)
    assert response.status_code == HTTPStatus.BAD_REQUEST
    predictions.predict.assert_not_awaited()


async def test_predict_rejects_undecodable_image(client: httpx.AsyncClient, predictions: MockType) -> None:
    predictions.predict.side_effect = InvalidImageError
    response = await client.post("/prediction/", files=photos(), headers=BEARER)
    assert response.status_code == HTTPStatus.BAD_REQUEST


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
    response = await client.post("/prediction/", files=photos(), headers=headers)
    assert response.status_code == HTTPStatus.UNAUTHORIZED
    assert response.headers["WWW-Authenticate"] == "Bearer"
    predictions.predict.assert_not_awaited()


async def test_label_sets_label_of_image(client: httpx.AsyncClient, predictions: MockType) -> None:
    image = upload(label="4483")
    predictions.index.set_label.return_value = image
    response = await client.patch("/prediction/label", json={"id": str(image.id), "label": "4483"}, headers=BEARER)
    assert response.status_code == HTTPStatus.OK
    assert response.json()["label"] == "4483"
    predictions.index.set_label.assert_awaited_once_with(INSTALLATION, image.id, "4483")


async def test_label_returns_not_found_without_matching_image(client: httpx.AsyncClient, predictions: MockType) -> None:
    predictions.index.set_label.return_value = None
    response = await client.patch("/prediction/label", json={"id": str(uuid.uuid4()), "label": "4483"}, headers=BEARER)
    assert response.status_code == HTTPStatus.NOT_FOUND


@pytest.mark.parametrize("label", ["abc", "4483-1", "4483_"])
async def test_label_rejects_malformed_label(client: httpx.AsyncClient, predictions: MockType, label: str) -> None:
    response = await client.patch("/prediction/label", json={"id": str(uuid.uuid4()), "label": label}, headers=BEARER)
    assert response.status_code == HTTPStatus.UNPROCESSABLE_CONTENT
    predictions.index.set_label.assert_not_awaited()


async def test_set_returns_summary(client: httpx.AsyncClient, bricklink: MockType, set_info: Callable[[str], SetInfo]) -> None:
    bricklink.get_info.return_value = set_info(SET_NO)
    response = await client.get(f"/bricklink/set/{SET_NO}", headers=BEARER)
    assert response.status_code == HTTPStatus.OK
    assert response.json() == {
        "no": SET_NO,
        "name": f"Set {SET_NO}",
        "url": f"https://www.bricklink.com/v2/catalog/catalogitem.page?S={SET_NO}",
        "box_image_path": f"OL/{SET_NO}.jpg",
        "year_released": 2003,
        "price": SOLD,
    }
    bricklink.get_info.assert_awaited_once_with(SET_NO)


async def test_set_exists_returns_ok_for_known_set(
    client: httpx.AsyncClient, bricklink: MockType, set_info: Callable[[str], SetInfo]
) -> None:
    bricklink.get_item.return_value = set_info(SET_NO).set
    response = await client.get(f"/bricklink/set/{SET_NO}/exists", headers=BEARER)
    assert response.status_code == HTTPStatus.OK
    bricklink.get_item.assert_awaited_once_with("SET", SET_NO)


async def test_set_exists_returns_not_found_for_unknown_set(client: httpx.AsyncClient, bricklink: MockType) -> None:
    bricklink.get_item.side_effect = BricklinkError(HTTPStatus.NOT_FOUND, "RESOURCE_NOT_FOUND")
    response = await client.get(f"/bricklink/set/{SET_NO}/exists", headers=BEARER)
    assert response.status_code == HTTPStatus.NOT_FOUND


async def test_image_returns_cutout_png(client: httpx.AsyncClient, bricklink: MockType) -> None:
    bricklink.get_image.return_value = Cutout(png=b"png bytes")
    response = await client.get("/bricklink/image", params={"path": f"SL/{SET_NO}.jpg"}, headers=BEARER)
    assert response.status_code == HTTPStatus.OK
    assert response.headers["content-type"] == "image/png"
    assert response.content == b"png bytes"
    bricklink.get_image.assert_awaited_once_with(f"SL/{SET_NO}.jpg")


@pytest.mark.parametrize("path", [f"/bricklink/set/{SET_NO}", f"/bricklink/set/{SET_NO}/detailed"])
@pytest.mark.parametrize(
    ("error", "status"),
    [
        (BricklinkError(HTTPStatus.NOT_FOUND, "RESOURCE_NOT_FOUND"), HTTPStatus.NOT_FOUND),
        (BricklinkError(HTTPStatus.BAD_REQUEST, "INVALID_URI"), HTTPStatus.BAD_GATEWAY),
        (httpx.ConnectError("connection refused"), HTTPStatus.BAD_GATEWAY),
    ],
    ids=["not-found", "bricklink-error", "unreachable"],
)
async def test_set_maps_bricklink_failures(
    client: httpx.AsyncClient, bricklink: MockType, path: str, error: Exception, status: HTTPStatus
) -> None:
    bricklink.get_info.side_effect = error
    bricklink.get_details.side_effect = error
    response = await client.get(path, headers=BEARER)
    assert response.status_code == status


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (
            httpx.HTTPStatusError(
                "not found", request=httpx.Request("GET", "/"), response=httpx.Response(HTTPStatus.NOT_FOUND)
            ),
            HTTPStatus.BAD_GATEWAY,
        ),
        (httpx.ConnectError("connection refused"), HTTPStatus.BAD_GATEWAY),
    ],
    ids=["missing", "unreachable"],
)
async def test_image_maps_fetch_failures(
    client: httpx.AsyncClient, bricklink: MockType, error: Exception, status: HTTPStatus
) -> None:
    bricklink.get_image.side_effect = error
    response = await client.get("/bricklink/image", params={"path": f"SL/{SET_NO}.jpg"}, headers=BEARER)
    assert response.status_code == status


@pytest.mark.parametrize(
    "path",
    [
        f"/bricklink/set/{SET_NO}",
        f"/bricklink/set/{SET_NO}/detailed",
        f"/bricklink/set/{SET_NO}/exists",
        f"/bricklink/image?path=SL/{SET_NO}.jpg",
    ],
)
async def test_bricklink_requires_valid_access_token(client: httpx.AsyncClient, bricklink: MockType, path: str) -> None:
    response = await client.get(path)
    assert response.status_code == HTTPStatus.UNAUTHORIZED
    bricklink.get_info.assert_not_awaited()
    bricklink.get_details.assert_not_awaited()
    bricklink.get_item.assert_not_awaited()
    bricklink.get_image.assert_not_awaited()


async def test_set_is_unavailable_when_bricklink_is_disabled(app: FastAPI, client: httpx.AsyncClient) -> None:
    del app.dependency_overrides[get_bricklink_client]
    app.state.bricklink = None
    response = await client.get(f"/bricklink/set/{SET_NO}", headers=BEARER)
    assert response.status_code == HTTPStatus.SERVICE_UNAVAILABLE
