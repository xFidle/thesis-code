import httpx
import pytest

from collector.request import ClientConfig, create_httpx_client


@pytest.fixture
def httpx_client() -> httpx.AsyncClient:
    cfg = ClientConfig(
        http2=True,
        max_connections=32,
        max_keepalive_connections=32,
        timeout=10,
    )
    return create_httpx_client(cfg)
