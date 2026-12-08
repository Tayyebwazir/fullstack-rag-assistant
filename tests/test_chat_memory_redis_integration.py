"""Opt-in multiprocess tests against a dedicated real Redis database."""
import multiprocessing
import os
import time
import uuid

import pytest
import redis


def _append_worker(url, uid, tenant, conv, barrier, prefix, capacity=None):
    from app.services.chat_memory import ChatMemoryStore
    from app.services import chat_memory
    chat_memory.CHAT_MEMORY_REDIS_URL = url
    chat_memory.CHAT_MEMORY_REDIS_KEY_PREFIX = prefix
    chat_memory.CHAT_MEMORY_REDIS_CONNECT_TIMEOUT = 30.0
    chat_memory.CHAT_MEMORY_REDIS_SOCKET_TIMEOUT = 30.0
    if capacity is not None:
        chat_memory.CHAT_MEMORY_MAX_CONVERSATIONS_PER_USER = capacity
    store = ChatMemoryStore(window_size=20)
    barrier.wait(timeout=60)
    store.append_turn(uid, tenant, conv, "worker question", "worker answer")


def _create_distinct_worker(url, uid, tenant, conv, barrier, result_queue, user_limit, global_limit, prefix):
    from app.services import chat_memory
    from app.services.chat_memory import ChatMemoryStore, ConversationCapacityError
    chat_memory.CHAT_MEMORY_REDIS_URL = url
    chat_memory.CHAT_MEMORY_REDIS_KEY_PREFIX = prefix
    chat_memory.CHAT_MEMORY_REDIS_CONNECT_TIMEOUT = 30.0
    chat_memory.CHAT_MEMORY_REDIS_SOCKET_TIMEOUT = 30.0
    chat_memory.CHAT_MEMORY_MAX_CONVERSATIONS_PER_USER = user_limit
    chat_memory.CHAT_MEMORY_MAX_CONVERSATIONS_GLOBAL = global_limit
    store = ChatMemoryStore(window_size=6)
    barrier.wait(timeout=60)
    try:
        store.append_turn(uid, tenant, conv, "q", "a")
        result_queue.put((conv, True))
    except ConversationCapacityError:
        result_queue.put((conv, False))


@pytest.mark.redis_integration
def test_chat_memory_shared_restart_isolation_and_ttl(monkeypatch):
    url = os.getenv("CHAT_MEMORY_REDIS_TEST_URL", "").strip()
    if not url:
        pytest.skip("Set CHAT_MEMORY_REDIS_TEST_URL to a dedicated Redis database")
    monkeypatch.setenv("CHAT_MEMORY_REDIS_URL", url)
    from app.services import chat_memory

    monkeypatch.setattr(chat_memory, "CHAT_MEMORY_REDIS_URL", url)
    chat_memory.get_chat_memory_redis_client.cache_clear()
    client = redis.Redis.from_url(url, socket_connect_timeout=10, socket_timeout=30)
    namespace = f"chat-memory-test:{uuid.uuid4().hex}"
    monkeypatch.setattr(chat_memory, "CHAT_MEMORY_REDIS_KEY_PREFIX", namespace)
    uid, tenant, conv = namespace, "tenant-a", "conversation-a"
    key = chat_memory.ChatMemoryStore._redis_key((uid, tenant, conv))
    try:
        client.ping()
        # Give test-owned key namespace unique isolation through a UUID UID.
        count = 4
        ctx = multiprocessing.get_context("spawn")
        barrier = ctx.Barrier(count)
        workers = [ctx.Process(target=_append_worker, args=(url, uid, tenant, conv, barrier, namespace, None)) for _ in range(count)]
        for process in workers: process.start()
        for process in workers:
            process.join(timeout=90)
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

        # Existing shared conversation counts toward the global cap.
        monkeypatch.setattr(chat_memory, "CHAT_MEMORY_MAX_CONVERSATIONS_PER_USER", 100)
        monkeypatch.setattr(chat_memory, "CHAT_MEMORY_MAX_CONVERSATIONS_GLOBAL", 3)
        global_count = 4
        barrier = ctx.Barrier(global_count)
        result_queue = ctx.Queue()
        global_workers = [ctx.Process(
            target=_create_distinct_worker,
            args=(url, f"global-{uuid.uuid4().hex}-{i}", "tenant", f"global-conv-{i}", barrier, result_queue, 100, 3, namespace),
        ) for i in range(global_count)]
        for process in global_workers: process.start()
        global_results = [result_queue.get(timeout=90) for _ in global_workers]
        for process in global_workers:
            process.join(timeout=90)
            assert process.exitcode == 0
        assert sum(accepted for _, accepted in global_results) == 2

        monkeypatch.setattr(chat_memory, "CHAT_MEMORY_TTL_SECONDS", 1)
        monkeypatch.setattr(chat_memory, "CHAT_MEMORY_MAX_CONVERSATIONS_PER_USER", 1)
        monkeypatch.setattr(chat_memory, "CHAT_MEMORY_MAX_CONVERSATIONS_GLOBAL", 100)
        ttl_uid = f"ttl-user-{uuid.uuid4().hex}"
        ttl_conv = f"ttl-{uuid.uuid4().hex}"
        store.append_turn(ttl_uid, tenant, ttl_conv, "expire me", "answer")
        ttl_key = store._redis_key((ttl_uid, tenant, ttl_conv))
        assert client.ttl(ttl_key) == 1
        time.sleep(1.2)
        assert client.exists(ttl_key) == 0
        store.append_turn(ttl_uid, tenant, f"after-ttl-{uuid.uuid4().hex}", "new conversation", "answer")

        # Simultaneous distinct conversation creation must respect both caps.
        user_limit_uid = f"capacity-user-{uuid.uuid4().hex}"
        cap_count = 8
        barrier = ctx.Barrier(cap_count)
        result_queue = ctx.Queue()
        creators = [ctx.Process(
            target=_create_distinct_worker,
            args=(url, user_limit_uid, f"tenant-{i % 2}", f"conv-{i}", barrier, result_queue, 3, 100, namespace),
        ) for i in range(cap_count)]
        for process in creators: process.start()
        results = [result_queue.get(timeout=90) for _ in creators]
        for process in creators:
            process.join(timeout=90)
            assert process.exitcode == 0
        assert sum(accepted for _, accepted in results) == 3

        # Per-user capacity spans tenants; the global cap also rejects new users.
        isolated_uid = f"tenant-limit-{uuid.uuid4().hex}"
        limited = chat_memory.ChatMemoryStore(window_size=6)
        monkeypatch.setattr(chat_memory, "CHAT_MEMORY_MAX_CONVERSATIONS_PER_USER", 1)
        monkeypatch.setattr(chat_memory, "CHAT_MEMORY_MAX_CONVERSATIONS_GLOBAL", 100)
        limited.append_turn(isolated_uid, "tenant-one", "first", "q", "a")
        with pytest.raises(chat_memory.ConversationCapacityError):
            limited.append_turn(isolated_uid, "tenant-two", "second", "q", "a")
    finally:
        keys = list(client.scan_iter(match=f"{{chat-memory}}:{namespace}:conversation:*"))
        if keys:
            client.delete(*keys)
        indexes = list(client.scan_iter(match=f"{{chat-memory}}:{namespace}:user-index:*")) + list(client.scan_iter(match=f"{{chat-memory}}:{namespace}:global-index"))
        for index in indexes:
            client.delete(index)
        chat_memory.get_chat_memory_redis_client.cache_clear()
        client.close()
