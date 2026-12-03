import os
from unittest.mock import MagicMock

import pytest
from pinecone.exceptions import NotFoundException
from tenacity import wait_none

# The datastore module reads these at import time. Pinecone() and pc.Index() do
# not make network calls, so dummy values are enough for these tests.
os.environ.setdefault("PINECONE_API_KEY", "test-key")
os.environ.setdefault("PINECONE_INDEX_HOST", "test-index.svc.example.pinecone.io")

from datastore.providers.pinecone_datastore import PineconeDataStore  # noqa: E402


@pytest.fixture
def store(monkeypatch) -> PineconeDataStore:
    # Remove the retry back-off so a failing delete does not sleep in tests.
    monkeypatch.setattr(PineconeDataStore.delete.retry, "wait", wait_none())
    datastore = PineconeDataStore()
    datastore.index = MagicMock()
    return datastore


async def test_delete_all_succeeds(store):
    assert await store.delete(delete_all=True, namespace="abc") is True
    store.index.delete.assert_called_once_with(delete_all=True, namespace="abc")


async def test_delete_all_on_missing_namespace_is_success_without_retry(store):
    store.index.delete.side_effect = NotFoundException(status=404, reason="Not Found")

    assert await store.delete(delete_all=True, namespace="never-stored") is True
    # A 404 cannot change on retry, so Pinecone is asked exactly once.
    assert store.index.delete.call_count == 1


async def test_delete_all_still_raises_on_other_errors(store):
    store.index.delete.side_effect = RuntimeError("pinecone unavailable")

    with pytest.raises(Exception):
        await store.delete(delete_all=True, namespace="abc")
    # Real failures are still retried (3 attempts) and then surfaced.
    assert store.index.delete.call_count == 3
