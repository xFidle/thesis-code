from http import HTTPStatus

import httpx
import pytest
from pydantic import HttpUrl, SecretStr
from pytest_httpx import HTTPXMock

from collector.rebrickable import RebrickableCredentials, _candidates_ids, fetch_reference_image
from collector.request import NetworkClient
from tests._types import RetriesConfigFactory

SET_ID = "1234"


# ========
# fixtures
# ========
@pytest.fixture
def credentials() -> RebrickableCredentials:
    return RebrickableCredentials(api_key=SecretStr("test_api_key"))


# =================
# `_candidates_ids`
# =================
def test_candidates_are_properly_generated() -> None:
    assert _candidates_ids(SET_ID, 3) == ["1234-1", "1234-2", "1234-3"]


# =======================
# `fetch_reference_image`
# =======================
async def test_fetch_reference_image_raises_after_all_tries(
    credentials: RebrickableCredentials,
    httpx_mock: HTTPXMock,
    retries_config: RetriesConfigFactory,
    httpx_client: httpx.AsyncClient,
) -> None:
    for candidate in _candidates_ids(SET_ID, 3):
        httpx_mock.add_response(
            status_code=HTTPStatus.NOT_FOUND,
            url=f"https://rebrickable.com/api/v3/lego/sets/{candidate}/",
        )

    nc = NetworkClient(cfg=retries_config(), client=httpx_client)
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await fetch_reference_image(nc, credentials, SET_ID)
    assert exc_info.value.response.status_code == HTTPStatus.NOT_FOUND


@pytest.mark.parametrize(
    ("success"),
    [1, 2, 3],
    ids=["first", "second", "third"],
)
async def test_fetch_reference_image_success_after_nth_try(
    success: int,
    credentials: RebrickableCredentials,
    httpx_mock: HTTPXMock,
    retries_config: RetriesConfigFactory,
    httpx_client: httpx.AsyncClient,
) -> None:
    for i, candidate in enumerate(_candidates_ids(SET_ID, 3)):
        if i + 1 == success:
            httpx_mock.add_response(
                status_code=HTTPStatus.OK,
                url=f"https://rebrickable.com/api/v3/lego/sets/{candidate}/",
                json={"set_img_url": "https://www.example.com/img"},
            )
            break
        else:
            httpx_mock.add_response(
                status_code=HTTPStatus.NOT_FOUND,
                url=f"https://rebrickable.com/api/v3/lego/sets/{candidate}/",
            )

    nc = NetworkClient(cfg=retries_config(), client=httpx_client)
    response = await fetch_reference_image(nc, credentials, SET_ID)
    assert response.set_img_url == HttpUrl("https://www.example.com/img")
