import httpx
import pytest
from pytest_httpx import HTTPXMock

from microservice.storage import HttpStorage


async def test_put_uploads_under_unique_key(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(method="PUT", is_reusable=True)
    async with httpx.AsyncClient(base_url="http://storage") as client:
        keys = [await HttpStorage(client).put(b"data", ".png") for _ in range(2)]

    assert keys[0] != keys[1]
    assert all(k.startswith("uploads/") and k.endswith(".png") for k in keys)
    assert [(r.url.path, r.content) for r in httpx_mock.get_requests()] == [(f"/{k}", b"data") for k in keys]


async def test_put_raises_on_error_response(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(method="PUT", status_code=500)
    async with httpx.AsyncClient(base_url="http://storage") as client:
        with pytest.raises(httpx.HTTPStatusError):
            await HttpStorage(client).put(b"data", ".png")
