"""Opt-in multiprocess tests against a dedicated real Redis database."""
import multiprocessing
import os
import time
import uuid

import pytest
import redis


def _append_worker(url, uid, tenant, conv, barrier):
    from app.services.chat_memory import ChatMemoryStore
    store = ChatMemoryStore(window_size=20)
    barrier.wait(timeout=20)
    store.append_turn(uid, tenant, conv, "worker question", "worker answer")


@pytest.mark.redis_integration
def test_chat_memory_shared_restart_isolation_and_ttl(monkeypatch):
    url = os.getenv("CHAT_MEMORY_REDIS_TEST_URL", "").strip()
    if not url:
        pytest.skip("Set CHAT_MEMORY_REDIS_TEST_URL to a dedicated Redis database")
    monkeypatch.setenv("CHAT_MEMORY_REDIS_URL", url)
    from app.services import chat_memory

    monkeypatch.setattr(chat_memory, "CHAT_MEMORY_REDIS_URL", url)
    chat_memory.get_chat_memory_redis_client.cache_clear()
    client = redis.Redis.from_url(url, socket_connect_timeout=2, socket_timeout=2)
    namespace = f"chat-memory-test:{uuid.uuid4().hex}"
    uid, tenant, conv = namespace, "tenant-a", "conversation-a"
    key = chat_memory.ChatMemoryStore._redis_key((uid, tenant, conv))
    try:
        client.ping()
        # Give test-owned key namespace unique isolation through a UUID UID.
        count = 4
        ctx = multiprocessing.get_context("spawn")
        barrier = ctx.Barrier(count)
        workers = [ctx.Process(target=_append_worker, args=(url, uid, tenant, conv, barrier)) for _ in range(count)]
        for process in workers: process.start()
        for process in workers:
            process.join(timeout=30)
            assert process.exitcode == 0

        store = chat_memory.ChatMemoryStore(window_size=20)
        history = store.get_history(uid, tenant, conv, window_size=20)
        assert len(history) == count * 2
        assert all(history[i]["role"] == "user" and history[i + 1]["role"] == "assistant" for i in range(0, len(history), 2))
        # A new store instance represents a backend process restart.
        restarted = chat_memory.ChatMemoryStore(window_size=20)
        assert restarted.get_history(uid, tenant, conv, window_size=20) == history
        assert restarted.get_history("other-user", tenant, conv, 20) == []
        assert restarted.get_history(uid, "other-tenant", conv, 20) == []

        monkeypatch.setattr(chat_memory, "CHAT_MEMORY_TTL_SECONDS", 1)
        ttl_conv = f"ttl-{uuid.uuid4().hex}"
        store.append_turn(uid, tenant, ttl_conv, "expire me", "answer")
        ttl_key = store._redis_key((uid, tenant, ttl_conv))
        assert client.ttl(ttl_key) == 1
        time.sleep(1.2)
        assert client.exists(ttl_key) == 0
    finally:
        client.delete(key)
        chat_memory.get_chat_memory_redis_client.cache_clear()
        client.close()
