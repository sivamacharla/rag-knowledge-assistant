"""Query-result cache and conversation sessions, backed by Redis or an in-process fallback."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Protocol


class Cache(Protocol):
    name: str

    def get_json(self, key: str) -> Any | None: ...
    def set_json(self, key: str, value: Any, ttl: int) -> None: ...
    def incr(self, key: str) -> int: ...
    def get_int(self, key: str) -> int: ...
    def append_message(self, session_id: str, message: dict, ttl: int, max_messages: int) -> None: ...
    def get_messages(self, session_id: str) -> list[dict]: ...


class MemoryCache:
    name = "memory"

    def __init__(self):
        self._lock = threading.Lock()
        self._data: dict[str, tuple[float | None, Any]] = {}

    def _get(self, key: str) -> Any | None:
        item = self._data.get(key)
        if item is None:
            return None
        expires, value = item
        if expires is not None and expires < time.monotonic():
            del self._data[key]
            return None
        return value

    def get_json(self, key):
        with self._lock:
            value = self._get(key)
            return json.loads(value) if value is not None else None

    def set_json(self, key, value, ttl):
        with self._lock:
            self._data[key] = (time.monotonic() + ttl, json.dumps(value))

    def incr(self, key):
        with self._lock:
            value = int(self._get(key) or 0) + 1
            self._data[key] = (None, value)
            return value

    def get_int(self, key):
        with self._lock:
            return int(self._get(key) or 0)

    def append_message(self, session_id, message, ttl, max_messages):
        key = f"session:{session_id}"
        with self._lock:
            messages = list(self._get(key) or [])
            messages.append(message)
            self._data[key] = (time.monotonic() + ttl, messages[-max_messages:])

    def get_messages(self, session_id):
        with self._lock:
            return list(self._get(f"session:{session_id}") or [])


class RedisCache:
    name = "redis"

    def __init__(self, url: str, prefix: str = "rag:"):
        import redis

        self.client = redis.Redis.from_url(url, decode_responses=True, socket_timeout=2)
        self.client.ping()
        self.prefix = prefix

    def _k(self, key: str) -> str:
        return self.prefix + key

    def get_json(self, key):
        value = self.client.get(self._k(key))
        return json.loads(value) if value is not None else None

    def set_json(self, key, value, ttl):
        self.client.set(self._k(key), json.dumps(value), ex=ttl)

    def incr(self, key):
        return int(self.client.incr(self._k(key)))

    def get_int(self, key):
        return int(self.client.get(self._k(key)) or 0)

    def append_message(self, session_id, message, ttl, max_messages):
        key = self._k(f"session:{session_id}")
        pipe = self.client.pipeline()
        pipe.rpush(key, json.dumps(message))
        pipe.ltrim(key, -max_messages, -1)
        pipe.expire(key, ttl)
        pipe.execute()

    def get_messages(self, session_id):
        return [json.loads(m) for m in self.client.lrange(self._k(f"session:{session_id}"), 0, -1)]
