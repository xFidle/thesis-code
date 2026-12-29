import re
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from typing import Any

import httpx
import pytest
from pydantic import HttpUrl, SecretStr
from pytest_httpx import HTTPXMock

from collector.ebay.config import (
    AuthToken,
    EbayCredentials,
    EbayMarketplace,
    EbayMarketplaceConfig,
    EbaySearchConfig,
)
from collector.ebay.fetcher import SEARCH_URL, TOKEN_URL, EbayFetcher, _search_params
from collector.request import NetworkClient
from tests._helpers import image, retries_config

SET_ID = "75192"
FETCH_ID = "f1"
SEARCH_PATTERN = re.compile(rf"{re.escape(SEARCH_URL)}\?.*")


# =======
# helpers
# =======
def image_url(name: str, size: int = 500) -> str:
    return f"https://i.ebayimg.com/images/g/{name}/s-l{size}.jpg"


def item(id: str, *images: str) -> dict[str, Any]:
    main, *additional = images
    return {
        "itemId": f"v1|{id}|0",
        "image": {"imageUrl": image_url(main)},
        "additionalImages": [{"imageUrl": image_url(name)} for name in additional],
    }


def search_cfg(
    query: str = "LEGO {set_id}",
    category_id: str = "19006",
    conditions: list[str] | None = None,
    page_size: int = 2,
    calls_per_set: int = 1,
) -> EbaySearchConfig:
    conditions = conditions or ["USED", "NEW"]
    return EbaySearchConfig(
        query=query,
        category_id=category_id,
        conditions=conditions,
        page_size=page_size,
        calls_per_set=calls_per_set,
    )


# ========
# fixtures
# ========
@pytest.fixture
def fetcher(httpx_client: httpx.AsyncClient) -> EbayFetcher:
    return EbayFetcher(
        network_client=NetworkClient(cfg=retries_config(), client=httpx_client),
        search_cfg=search_cfg(),
        creds=EbayCredentials(client_id=SecretStr("id"), secret_id=SecretStr("secret")),
        marketplace_cfg=EbayMarketplaceConfig(name=EbayMarketplace.US),
        _token=AuthToken(token=SecretStr("token"), expires_at=datetime.now(tz=UTC) + timedelta(hours=1)),
        _calls_per_set=1,
    )


# ================
# `_search_params`
# ================
@pytest.mark.parametrize(
    ("aspects", "expected"),
    [
        (
            {},
            None,
        ),
        (
            {"LEGO Set Number": "{set_id}"},
            "categoryId:19006,LEGO Set Number:{75192}",
        ),
        (
            {"LEGO Set Number": "{set_id}", "LEGO Theme": "Star Wars"},
            "categoryId:19006,LEGO Set Number:{75192},LEGO Theme:{Star Wars}",
        ),
    ],
    ids=["no_aspects", "one_aspect", "many_aspects"],
)
def test_search_params_builds_query(aspects: dict[str, str], expected: str | None) -> None:
    market = EbayMarketplaceConfig(name=EbayMarketplace.US, aspects=aspects)
    params = _search_params(search_cfg(), market, SET_ID)
    assert params["q"] == "LEGO 75192"
    assert params["category_ids"] == "19006"
    assert params["filter"] == "conditions:{USED,NEW}"
    assert params.get("aspect_filter") == expected


# =====================
# `EbayFetcher.fetch`
# =====================
async def test_fetch_follows_pagination(fetcher: EbayFetcher, httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url=SEARCH_PATTERN, json={"itemSummaries": [item("1", "a")], "next": "https://next"})
    httpx_mock.add_response(url=SEARCH_PATTERN, json={"itemSummaries": [item("2", "b")]})
    for name in ("a", "b"):
        httpx_mock.add_response(url=image_url(name, 1600), content=image())

    candidates = await fetcher.fetch(SET_ID, FETCH_ID, 0)
    assert [r.url.params["offset"] for r in httpx_mock.get_requests(url=SEARCH_PATTERN)] == ["0", "2"]
    assert [c.source_url for c in candidates] == [
        HttpUrl("https://www.ebay.com/itm/1"),
        HttpUrl("https://www.ebay.com/itm/2"),
    ]


async def test_fetch_collects_full_size_main_and_additional_images(fetcher: EbayFetcher, httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url=SEARCH_PATTERN, json={"itemSummaries": [item("1", "a", "b", "c")]})
    for name in ("a", "b", "c"):
        httpx_mock.add_response(url=image_url(name, 1600), content=image())

    candidates = await fetcher.fetch(SET_ID, FETCH_ID, 0)
    assert [c.photo_url for c in candidates] == [HttpUrl(image_url(name, 1600)) for name in ("a", "b", "c")]
    assert {(c.set_id, c.fetch_id, c.fetcher) for c in candidates} == {(SET_ID, FETCH_ID, "EBAY_US")}


async def test_fetch_skips_failed_downloads(fetcher: EbayFetcher, httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url=SEARCH_PATTERN, json={"itemSummaries": [item("1", "a", "b")]})
    httpx_mock.add_response(url=image_url("a", 1600), status_code=HTTPStatus.NOT_FOUND)
    httpx_mock.add_response(url=image_url("b", 1600), content=image())

    candidates = await fetcher.fetch(SET_ID, FETCH_ID, 0)
    assert [c.photo_url for c in candidates] == [HttpUrl(image_url("b", 1600))]


# =====================
# `EbayFetcher.token`
# =====================
@pytest.mark.parametrize(
    ("expires_in", "refreshed"),
    [
        (None, True),
        (timedelta(hours=-1), True),
        (timedelta(hours=1), False),
    ],
    ids=["missing", "expired", "valid"],
)
async def test_token_refreshes_only_when_needed(
    expires_in: timedelta | None, refreshed: bool, fetcher: EbayFetcher, httpx_mock: HTTPXMock
) -> None:
    fetcher._token = None
    if expires_in is not None:
        fetcher._token = AuthToken(token=SecretStr("old"), expires_at=datetime.now(tz=UTC) + expires_in)
    if refreshed:
        httpx_mock.add_response(url=TOKEN_URL, method="POST", json={"access_token": "new", "expires_in": 7200})

    token = await fetcher.token()
    assert token.token.get_secret_value() == ("new" if refreshed else "old")
