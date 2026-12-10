from collections.abc import AsyncIterator

import httpx
import pytest

from app.main import app


@pytest.fixture
def anyio_backend() -> str:
    """Keep ASGI tests on the asyncio backend used by the application."""

    return "asyncio"


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    """Call the FastAPI application directly through its ASGI interface."""

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as async_client:
        yield async_client
