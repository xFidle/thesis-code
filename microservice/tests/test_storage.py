import httpx2 as httpx
import pytest

from microservice.storage import HttpStorage


async def test_put_uploads_under_unique_key() -> None:
    requests: list[httpx.Request] = []
    transport = httpx.MockTransport(lambda request: requests.append(request) or httpx.Response(200))
    async with httpx.AsyncClient(base_url="http://storage", transport=transport) as client:
        keys = [await HttpStorage(client).put(b"data", ".png") for _ in range(2)]
    assert keys[0] != keys[1]
    assert all(k.startswith("uploads/") and k.endswith(".png") for k in keys)
    assert [(r.method, r.url.path, r.content) for r in requests] == [("PUT", f"/{k}", b"data") for k in keys]


async def test_put_raises_on_error_response() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(500))
    async with httpx.AsyncClient(base_url="http://storage", transport=transport) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await HttpStorage(client).put(b"data", ".png")
