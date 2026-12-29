import os
import tempfile

# Tests must never call real APIs or touch the developer's cache file.
os.environ.setdefault("GOOGLE_API_KEY", "test-key")
os.environ.setdefault(
    "LANGCHAIN_CACHE_PATH",
    os.path.join(tempfile.gettempdir(), "agents_pytest_cache.db"),
)

import pytest


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"
