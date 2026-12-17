from pathlib import Path

import httpx
import pytest

from microservice.storage import HttpStorage


async def test_put_uploads_to_dest_and_returns_it_as_key() -> None:
    requests: list[httpx.Request] = []
    transport = httpx.MockTransport(lambda request: requests.append(request) or httpx.Response(201))
    async with httpx.AsyncClient(base_url="http://storage", transport=transport) as client:
        key = await HttpStorage(client).put(Path("uploads/photo.png"), b"data")
    assert key == "uploads/photo.png"
    assert [(r.method, r.url.path, r.content) for r in requests] == [("PUT", "/uploads/photo.png", b"data")]


@pytest.mark.parametrize(("status", "healthy"), [(200, True), (404, False), (502, False)])
async def test_check_reports_health_endpoint_status(status: int, healthy: bool) -> None:
    requests: list[httpx.Request] = []
    transport = httpx.MockTransport(lambda request: requests.append(request) or httpx.Response(status))
    async with httpx.AsyncClient(base_url="http://storage", transport=transport) as client:
        assert await HttpStorage(client).check() is healthy
    assert [(r.method, r.url.path) for r in requests] == [("GET", "/health")]


async def test_check_reports_unreachable_storage_as_unhealthy() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with httpx.AsyncClient(base_url="http://storage", transport=httpx.MockTransport(refuse)) as client:
        assert await HttpStorage(client).check() is False


async def test_put_raises_on_error_response() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(500))
    async with httpx.AsyncClient(base_url="http://storage", transport=transport) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await HttpStorage(client).put(Path("uploads/photo.png"), b"data")
