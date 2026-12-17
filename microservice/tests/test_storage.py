from http import HTTPStatus

import httpx
import pytest

from microservice.storage import HttpStorage


@pytest.mark.parametrize(("status", "healthy"), [(HTTPStatus.OK, True), (HTTPStatus.BAD_GATEWAY, False)])
async def test_check_reports_health_endpoint_status(status: HTTPStatus, healthy: bool) -> None:
    requests: list[httpx.Request] = []
    transport = httpx.MockTransport(lambda request: requests.append(request) or httpx.Response(status))
    async with httpx.AsyncClient(base_url="http://storage", transport=transport) as client:
        assert await HttpStorage(client, "/files").check() is healthy
    assert [(r.method, r.url.path) for r in requests] == [("GET", "/health")]


async def test_check_reports_unreachable_storage_as_unhealthy() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with httpx.AsyncClient(base_url="http://storage", transport=httpx.MockTransport(refuse)) as client:
        assert await HttpStorage(client, "/files").check() is False
