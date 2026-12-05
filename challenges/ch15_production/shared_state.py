"""Shared Distributed State Backend for Challenge 15 (Redis + SQL + Dev Fallback).

Provides horizontally scalable shared state across stateless API replicas for:
- UI session cookies and CSRF tokens (`ui_session`)
- Scoped AI gateway response cache (`gw_cache`)
- Distributed rate limiting & spend windows (`rate_window`)
- Revoked token / JTI blacklist (`revoked_token`)

Supports Redis (`DESK_REDIS_URL=redis://...` or `rediss://...`) via `redis` if installed
or a zero-dependency RESP2 TCP/TLS client, shared SQL storage (`ProductionStore`), and an
in-process memory fallback strictly for local single-node development and unit tests.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import ssl
import threading
import time
from typing import Any, Dict, Optional, Tuple
from urllib.parse import unquote, urlparse

logger = logging.getLogger(__name__)


class RedisProtocolError(RuntimeError):
    """Raised when communicating with Redis fails."""


class RedisRESPClient:
    """Minimal thread-safe RESP2 client supporting TCP and TLS (`rediss://`) connections."""

    def __init__(self, redis_url: str, timeout: float = 3.0):
        parsed = urlparse(redis_url)
        if parsed.scheme not in {"redis", "rediss"}:
            raise ValueError(f"Unsupported Redis URL scheme: {parsed.scheme!r}")
        self.host = parsed.hostname or "127.0.0.1"
        self.port = int(parsed.port or (6380 if parsed.scheme == "rediss" else 6379))
        self.use_tls = parsed.scheme == "rediss"
        self.username = unquote(parsed.username) if parsed.username else None
        self.password = unquote(parsed.password) if parsed.password else None
        db_str = parsed.path.lstrip("/")
        self.db = int(db_str) if db_str.isdigit() else 0
        self.timeout = timeout
        self._lock = threading.Lock()
        self._sock: Optional[socket.socket] = None

    def _connect(self) -> socket.socket:
        raw = socket.create_connection((self.host, self.port), timeout=self.timeout)
        if self.use_tls:
            ctx = ssl.create_default_context()
            sock: socket.socket = ctx.wrap_socket(raw, server_hostname=self.host)
        else:
            sock = raw
        self._sock = sock
        if self.password is not None:
            auth_args = ["AUTH", self.username, self.password] if self.username else ["AUTH", self.password]
            self._send_and_read(sock, *auth_args)
        if self.db:
            self._send_and_read(sock, "SELECT", str(self.db))
        return sock

    def _close_sock(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    @staticmethod
    def _encode_cmd(*args: Any) -> bytes:
        parts = [f"*{len(args)}\r\n".encode("ascii")]
        for arg in args:
            b = arg if isinstance(arg, (bytes, bytearray)) else str(arg).encode("utf-8")
            parts.append(f"${len(b)}\r\n".encode("ascii"))
            parts.append(b)
            parts.append(b"\r\n")
        return b"".join(parts)

    @staticmethod
    def _read_line(sock: socket.socket, buf: bytearray) -> bytes:
        while True:
            idx = buf.find(b"\r\n")
            if idx != -1:
                line = bytes(buf[:idx])
                del buf[: idx + 2]
                return line
            chunk = sock.recv(4096)
            if not chunk:
                raise RedisProtocolError("Redis closed connection unexpectedly.")
            buf.extend(chunk)

    @classmethod
    def _read_exact(cls, sock: socket.socket, buf: bytearray, n: int) -> bytes:
        while len(buf) < n:
            chunk = sock.recv(4096)
            if not chunk:
                raise RedisProtocolError("Redis closed connection while reading bulk payload.")
            buf.extend(chunk)
        data = bytes(buf[:n])
        del buf[:n]
        return data

    @classmethod
    def _read_reply(cls, sock: socket.socket, buf: bytearray) -> Any:
        line = cls._read_line(sock, buf)
        prefix = line[:1]
        payload = line[1:]
        if prefix == b"+":
            return payload.decode("utf-8", errors="replace")
        if prefix == b"-":
            raise RedisProtocolError(payload.decode("utf-8", errors="replace"))
        if prefix == b":":
            return int(payload)
        if prefix == b"$":
            length = int(payload)
            if length == -1:
                return None
            data = cls._read_exact(sock, buf, length)
            crlf = cls._read_exact(sock, buf, 2)
            if crlf != b"\r\n":
                raise RedisProtocolError("Malformed RESP bulk terminator.")
            return data.decode("utf-8")
        if prefix == b"*":
            count = int(payload)
            if count == -1:
                return None
            return [cls._read_reply(sock, buf) for _ in range(count)]
        raise RedisProtocolError(f"Unsupported RESP prefix: {prefix!r}")

    def _send_and_read(self, sock: socket.socket, *args: Any) -> Any:
        sock.sendall(self._encode_cmd(*args))
        buf = bytearray()
        return self._read_reply(sock, buf)

    def command(self, *args: Any) -> Any:
        with self._lock:
            for attempt in range(2):
                try:
                    sock = self._sock or self._connect()
                    return self._send_and_read(sock, *args)
                except (OSError, RedisProtocolError) as exc:
                    self._close_sock()
                    if attempt == 1:
                        raise RedisProtocolError(f"Redis command failed: {exc}") from exc

    def ping(self) -> bool:
        return str(self.command("PING")).upper() == "PONG"

    def get(self, key: str) -> Optional[str]:
        val = self.command("GET", key)
        return str(val) if val is not None else None

    def set_ex(self, key: str, value: str, ttl_seconds: int) -> None:
        self.command("SET", key, value, "EX", max(1, int(ttl_seconds)))

    def delete(self, key: str) -> int:
        return int(self.command("DEL", key) or 0)

    def incr_window(self, key: str, window_seconds: int) -> int:
        val = int(self.command("INCR", key))
        if val == 1:
            self.command("EXPIRE", key, max(1, int(window_seconds)))
        return val


class SharedStateBackend:
    """Shared KV, cache, session, and rate-window store across stateless app replicas."""

    def __init__(
        self,
        redis_url: Optional[str] = None,
        sql_store: Optional[Any] = None,
        require_shared: Optional[bool] = None,
    ):
        env_redis = os.getenv("DESK_REDIS_URL", "").strip()
        self.redis_url = redis_url if redis_url is not None else env_redis
        self.sql_store = sql_store
        req_shared = (
            require_shared
            if require_shared is not None
            else os.getenv("DESK_REQUIRE_SHARED_STORAGE", "").strip() == "1"
        )
        self._lock = threading.Lock()
        self._mem_kv: Dict[str, Tuple[Optional[float], str]] = {}
        self._mem_counters: Dict[str, Tuple[float, int]] = {}
        self._redis: Optional[RedisRESPClient] = None

        if self.redis_url:
            self._redis = RedisRESPClient(self.redis_url)
            self.backend_mode = "redis"
        elif self.sql_store is not None and getattr(self.sql_store, "is_shared_db", False):
            self.backend_mode = f"sql_{getattr(self.sql_store, 'backend_name', 'postgres')}"
        elif self.sql_store is not None:
            self.backend_mode = "sql_local"
        else:
            self.backend_mode = "memory_local"

        if req_shared and self.backend_mode not in {"redis", "sql_postgres"}:
            raise RuntimeError(
                "DESK_REQUIRE_SHARED_STORAGE=1 requires DESK_REDIS_URL or a PostgreSQL DESK_DATABASE_URL."
            )
        if self.backend_mode == "memory_local":
            logger.debug("SharedStateBackend running in instance-local memory mode (dev/test).")

    def _full_key(self, namespace: str, key: str) -> str:
        return f"desk:{namespace}:{key}"

    def set_json(self, namespace: str, key: str, payload: Dict[str, Any], ttl_seconds: Optional[int] = None) -> None:
        raw = json.dumps(payload, ensure_ascii=False)
        fkey = self._full_key(namespace, key)
        if self._redis is not None:
            self._redis.set_ex(fkey, raw, ttl_seconds or 86400)
            return
        if self.sql_store is not None and hasattr(self.sql_store, "kv_set"):
            self.sql_store.kv_set(fkey, raw, ttl_seconds)
            return
        exp = (time.time() + ttl_seconds) if ttl_seconds else None
        with self._lock:
            self._mem_kv[fkey] = (exp, raw)

    def get_json(self, namespace: str, key: str) -> Optional[Dict[str, Any]]:
        fkey = self._full_key(namespace, key)
        raw: Optional[str] = None
        if self._redis is not None:
            raw = self._redis.get(fkey)
        elif self.sql_store is not None and hasattr(self.sql_store, "kv_get"):
            raw = self.sql_store.kv_get(fkey)
        else:
            with self._lock:
                item = self._mem_kv.get(fkey)
                if item is not None:
                    exp, val = item
                    if exp is not None and time.time() >= exp:
                        self._mem_kv.pop(fkey, None)
                    else:
                        raw = val
        if not raw:
            return None
        return json.loads(raw)

    def delete(self, namespace: str, key: str) -> None:
        fkey = self._full_key(namespace, key)
        if self._redis is not None:
            self._redis.delete(fkey)
            return
        if self.sql_store is not None and hasattr(self.sql_store, "kv_delete"):
            self.sql_store.kv_delete(fkey)
            return
        with self._lock:
            self._mem_kv.pop(fkey, None)

    def incr_rate_window(self, bucket_key: str, window_seconds: int = 60) -> int:
        fkey = self._full_key("rate", bucket_key)
        if self._redis is not None:
            return self._redis.incr_window(fkey, window_seconds)
        if self.sql_store is not None and hasattr(self.sql_store, "kv_incr_window"):
            return self.sql_store.kv_incr_window(fkey, window_seconds)
        now = time.time()
        with self._lock:
            cur = self._mem_counters.get(fkey)
            if cur is None or now >= cur[0]:
                self._mem_counters[fkey] = (now + window_seconds, 1)
                return 1
            nxt = cur[1] + 1
            self._mem_counters[fkey] = (cur[0], nxt)
            return nxt
