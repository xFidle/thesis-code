from datetime import timedelta

import pytest
from pydantic import SecretStr

from microservice.auth import TokenIssuer


@pytest.fixture
def issuer() -> TokenIssuer:
    return TokenIssuer(SecretStr("s" * 64), "HS256", access_ttl=timedelta(minutes=15), refresh_ttl=timedelta(days=30))
