import asyncio
from collections.abc import Callable
import sys
import pytest

try:
    import numpy
except ImportError:
    numpy = None  # type: ignore

if sys.platform == 'win32':
    # psycopg async mode requires SelectorEventLoop instead of Windows ProactorEventLoop
    def pytest_asyncio_loop_factories(
        config: pytest.Config,
        item: pytest.Item,
    ) -> dict[str, Callable[[], asyncio.AbstractEventLoop]]:
        return {'selector': asyncio.SelectorEventLoop}

__all__ = [
    'numpy'
]
