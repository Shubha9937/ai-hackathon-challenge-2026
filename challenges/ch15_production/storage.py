"""Persistent Multi-Tenant Storage, PostgreSQL/SQLite Backends & Hardened Auth (Challenge 15).

Supports:
- Dual SQL persistence: PostgreSQL (`DESK_DATABASE_URL=postgresql://...`) for horizontally scaled
  multi-replica deployments, and SQLite WAL (`platform.db`) for local development & tests.
- Shared KV & counter tables backing UI sessions, caches, rate windows, tenant artifacts, and releases.
- Hardened authentication:
  - Fail-closed production mode (`DESK_PRODUCTION_MODE=1` / `DESK_ENV=production`) forbidding built-in dev tokens.
  - OAuth 2.0 / OIDC JWT verification (RS256/ES256 via JWKS/PEM or HS256 via CSPRNG secret, strict `alg`/`exp`/`iss`/`aud`).
  - Token expiry enforcement, SHA-256 revocation (`revoked_tokens`), and CSPRNG token rotation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import secrets
import sqlite3
import threading
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import uuid

import jwt

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
    from psycopg2.pool import ThreadedConnectionPool
except ImportError:  # pragma: no cover
    psycopg2 = None
    RealDictCursor = None
    ThreadedConnectionPool = None

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_PROD_DB = BASE_DIR / "prod_store" / "platform.db"


def _is_production_env() -> bool:
    return (
        os.getenv("DESK_PRODUCTION_MODE", "").strip() == "1"
        or os.getenv("DESK_ENV", "").strip().lower() == "production"
    )


def _token_fingerprint(token_or_id: str) -> str:
    """Return non-reversible SHA-256 hex digest for storing revocation records without plaintext tokens."""
    return hashlib.sha256(token_or_id.encode("utf-8")).hexdigest()


def _parse_expiry(raw: Any) -> Optional[float]:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    try:
        return float(s)
    except ValueError:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.timestamp()


@dataclass(frozen=True)
class TenantPrincipal:
    """Authenticated user & tenant identity propagated through API -> Agent -> Tools -> MCP -> Store."""

    token: str
    user_id: str
    tenant_id: str
    role: Literal["viewer", "operator", "admin"] = "operator"
    permission_mode: Literal["read-only", "ask-on-write", "auto"] = "ask-on-write"
    tenant_budget_usd: float = 10.0
    expires_at: Optional[float] = None
    token_id: str = ""

    def is_expired(self, now: Optional[float] = None) -> bool:
        if self.expires_at is None:
            return False
        return (now if now is not None else time.time()) >= self.expires_at

    def can_write(self) -> bool:
        return self.role != "viewer" and self.permission_mode != "read-only"

    def mcp_scopes(self) -> List[str]:
        """Derive least-privilege MCP OAuth scopes from role & permission mode."""
        if not self.can_write():
            return ["read"]
        if self.role == "admin":
            return ["read", "write", "admin"]
        return ["read", "write"]


# Built-in development/CI API tokens (FORBIDDEN when DESK_PRODUCTION_MODE=1 or DESK_ENV=production)
DEFAULT_TOKENS: Dict[str, TenantPrincipal] = {
    "tok-tenant-a-ops": TenantPrincipal(
        token="tok-tenant-a-ops",
        user_id="alice@tenanta.example",
        tenant_id="tenant_a",
        role="operator",
        permission_mode="ask-on-write",
        tenant_budget_usd=5.0,
    ),
    "tok-tenant-a-ro": TenantPrincipal(
        token="tok-tenant-a-ro",
        user_id="viewer@tenanta.example",
        tenant_id="tenant_a",
        role="viewer",
        permission_mode="read-only",
        tenant_budget_usd=2.0,
    ),
    "tok-tenant-b-ops": TenantPrincipal(
        token="tok-tenant-b-ops",
        user_id="bob@tenantb.example",
        tenant_id="tenant_b",
        role="operator",
        permission_mode="ask-on-write",
        tenant_budget_usd=5.0,
    ),
    "tok-admin": TenantPrincipal(
        token="tok-admin",
        user_id="oncall@meridiansupply.example.com",
        tenant_id="meridian_internal",
        role="admin",
        permission_mode="auto",
        tenant_budget_usd=20.0,
    ),
}


def mask_user_id(user_id: str) -> str:
    """Mask email/user identifier before displaying in UI or dashboards."""
    val = str(user_id or "").strip()
    if "@" in val:
        local, domain = val.split("@", 1)
        prefix = local[:1] if local else "*"
        return f"{prefix}***@{domain}"
    if len(val) <= 2:
        return "**"
    return f"{val[0]}***{val[-1]}"


class OIDCJWTValidator:
    """Strict OAuth 2.0 / OIDC JWT verifier enforcing pinned algorithms, exp, iss, and aud."""

    ASYMMETRIC_ALGS = ("RS256", "ES256", "RS384", "ES384")
    SYMMETRIC_ALGS = ("HS256",)

    def __init__(
        self,
        jwks_url: Optional[str] = None,
        public_key_pem: Optional[str] = None,
        hs256_secret: Optional[str] = None,
        issuer: Optional[str] = None,
        audience: Optional[str] = None,
    ):
        self.jwks_url = (jwks_url if jwks_url is not None else os.getenv("DESK_OIDC_JWKS_URL", "")).strip()
        self.public_key_pem = (
            public_key_pem if public_key_pem is not None else os.getenv("DESK_JWT_PUBLIC_KEY_PEM", "")
        ).strip()
        self.hs256_secret = (hs256_secret if hs256_secret is not None else os.getenv("DESK_JWT_SECRET", "")).strip()
        self.issuer = (issuer if issuer is not None else os.getenv("DESK_OIDC_ISSUER", "")).strip() or None
        self.audience = (audience if audience is not None else os.getenv("DESK_OIDC_AUDIENCE", "")).strip() or None
        self._jwk_client = jwt.PyJWKClient(self.jwks_url) if self.jwks_url else None

        if self.hs256_secret and len(self.hs256_secret) < 32:
            raise ValueError("DESK_JWT_SECRET must be at least 32 characters.")

    @property
    def configured(self) -> bool:
        return bool(self.jwks_url or self.public_key_pem or self.hs256_secret)

    def verify(self, raw_token: str) -> Optional[TenantPrincipal]:
        if not self.configured or raw_token.count(".") != 2:
            return None
        try:
            unverified_hdr = jwt.get_unverified_header(raw_token)
        except jwt.PyJWTError:
            return None

        hdr_alg = str(unverified_hdr.get("alg", "")).strip()
        if not hdr_alg or hdr_alg.lower() == "none":
            return None

        # Prevent key-confusion attacks: never accept HS256 when only asymmetric keys are configured,
        # and hardcode allowed algorithms per key configuration.
        if self._jwk_client is not None or self.public_key_pem:
            if hdr_alg not in self.ASYMMETRIC_ALGS:
                return None
            allowed_algs = list(self.ASYMMETRIC_ALGS)
            signing_key: Any = (
                self._jwk_client.get_signing_key_from_jwt(raw_token).key
                if self._jwk_client is not None
                else self.public_key_pem
            )
        elif self.hs256_secret:
            if hdr_alg not in self.SYMMETRIC_ALGS:
                return None
            allowed_algs = list(self.SYMMETRIC_ALGS)
            signing_key = self.hs256_secret
        else:
            return None

        decode_kwargs: Dict[str, Any] = {
            "algorithms": allowed_algs,
            "options": {"require": ["exp", "sub"], "verify_exp": True, "verify_nbf": True},
            "leeway": 10,
        }
        if self.issuer:
            decode_kwargs["issuer"] = self.issuer
        if self.audience:
            decode_kwargs["audience"] = self.audience
        else:
            decode_kwargs["options"]["verify_aud"] = False

        try:
            claims = jwt.decode(raw_token, signing_key, **decode_kwargs)
        except jwt.PyJWTError:
            return None

        user_id = str(claims.get("email") or claims.get("sub") or "").strip()
        tenant_id = str(claims.get("tenant_id") or claims.get("tid") or "").strip()
        if not user_id or not tenant_id:
            return None

        raw_role = str(claims.get("role") or "").strip().lower()
        if not raw_role and isinstance(claims.get("roles"), list) and claims["roles"]:
            raw_role = str(claims["roles"][0]).strip().lower()
        role: Literal["viewer", "operator", "admin"] = (
            raw_role if raw_role in {"viewer", "operator", "admin"} else "viewer"  # type: ignore[assignment]
        )

        raw_perm = str(claims.get("permission_mode") or "").strip().lower()
        if raw_perm in {"read-only", "ask-on-write", "auto"}:
            perm_mode: Literal["read-only", "ask-on-write", "auto"] = raw_perm  # type: ignore[assignment]
        elif role == "admin":
            perm_mode = "auto"
        elif role == "operator":
            perm_mode = "ask-on-write"
        else:
            perm_mode = "read-only"

        budget = float(claims.get("tenant_budget_usd", 10.0))
        jti = str(claims.get("jti") or _token_fingerprint(raw_token))
        exp = _parse_expiry(claims.get("exp"))
        return TenantPrincipal(
            token=jti,
            user_id=user_id,
            tenant_id=tenant_id,
            role=role,
            permission_mode=perm_mode,
            tenant_budget_usd=budget,
            expires_at=exp,
            token_id=jti,
        )


def _load_tokens_from_env(
    allow_default_tokens: Optional[bool] = None,
    oidc_validator: Optional[OIDCJWTValidator] = None,
) -> Dict[str, TenantPrincipal]:
    """Load tenant API tokens from environment in production; forbid built-in dev tokens in prod."""
    tokens_json = os.getenv("DESK_API_TOKENS_JSON", "").strip()
    admin_tok = os.getenv("DESK_ADMIN_TOKEN", "").strip()
    prod_mode = _is_production_env()

    loaded: Dict[str, TenantPrincipal] = {}
    if tokens_json:
        raw = json.loads(tokens_json)
        if not isinstance(raw, dict):
            raise ValueError("DESK_API_TOKENS_JSON must decode to a JSON object keyed by token.")
        for tok, meta in raw.items():
            clean_tok = str(tok).strip()
            if not clean_tok or not isinstance(meta, dict):
                raise ValueError("Invalid token entry in DESK_API_TOKENS_JSON.")
            role = meta.get("role", "operator")
            if role not in {"viewer", "operator", "admin"}:
                raise ValueError(f"Unsupported role in token entry: {role!r}")
            perm = meta.get("permission_mode", "read-only" if role == "viewer" else "ask-on-write")
            loaded[clean_tok] = TenantPrincipal(
                token=clean_tok,
                user_id=str(meta.get("user_id", "ops@meridian.internal")),
                tenant_id=str(meta.get("tenant_id", "default")),
                role=role,
                permission_mode=perm,
                tenant_budget_usd=float(meta.get("tenant_budget_usd", 10.0)),
                expires_at=_parse_expiry(meta.get("expires_at")),
                token_id=str(meta.get("token_id") or clean_tok),
            )

    if admin_tok:
        loaded[admin_tok] = TenantPrincipal(
            token=admin_tok,
            user_id=os.getenv("DESK_ADMIN_USER", "oncall@meridiansupply.example.com"),
            tenant_id="meridian_internal",
            role="admin",
            permission_mode="auto",
            tenant_budget_usd=float(os.getenv("DESK_ADMIN_BUDGET_USD", "20.0")),
            expires_at=_parse_expiry(os.getenv("DESK_ADMIN_TOKEN_EXPIRES_AT")),
            token_id=admin_tok,
        )

    if loaded:
        return loaded

    if prod_mode:
        if oidc_validator is not None and oidc_validator.configured:
            # OIDC/JWT is configured; static bearer tokens are intentionally empty.
            return {}
        raise RuntimeError(
            "DESK_API_TOKENS_JSON, DESK_ADMIN_TOKEN, or OIDC/JWT config must be set when production mode is active; built-in dev tokens are forbidden."
        )

    if allow_default_tokens is False:
        return {}
    return dict(DEFAULT_TOKENS)


class ProductionStore:
    """Horizontally scalable SQL storage (PostgreSQL prod / SQLite dev) + hardened token/JWT lifecycle."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        database_url: Optional[str] = None,
        allow_default_tokens: Optional[bool] = None,
        oidc_validator: Optional[OIDCJWTValidator] = None,
        shared_state: Optional[Any] = None,
    ):
        raw_url = (database_url if database_url is not None else os.getenv("DESK_DATABASE_URL", "")).strip()
        self.database_url = raw_url
        self._lock = threading.Lock()
        self._pg_pool: Optional[Any] = None

        if raw_url.startswith("postgresql://") or raw_url.startswith("postgres://"):
            if psycopg2 is None or ThreadedConnectionPool is None:
                raise RuntimeError("psycopg2-binary is required for PostgreSQL DESK_DATABASE_URL.")
            self.backend_name = "postgres"
            self.is_shared_db = True
            self.db_path = Path(db_path or DEFAULT_PROD_DB)
            self._pg_pool = ThreadedConnectionPool(minconn=1, maxconn=20, dsn=raw_url)
        else:
            if os.getenv("DESK_REQUIRE_SHARED_STORAGE", "").strip() == "1":
                raise RuntimeError(
                    "DESK_REQUIRE_SHARED_STORAGE=1 requires a PostgreSQL DESK_DATABASE_URL instead of local SQLite."
                )
            self.backend_name = "sqlite"
            self.is_shared_db = False
            if raw_url.startswith("sqlite:///"):
                self.db_path = Path(raw_url[len("sqlite:///"):])
            else:
                self.db_path = Path(db_path or DEFAULT_PROD_DB)
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.oidc_validator = oidc_validator or OIDCJWTValidator()
        self.shared_state = shared_state
        self._tokens: Dict[str, TenantPrincipal] = _load_tokens_from_env(
            allow_default_tokens=allow_default_tokens,
            oidc_validator=self.oidc_validator,
        )
        self._init_schema()

    def _acquire(self) -> Tuple[Any, bool]:
        if self.backend_name == "postgres":
            conn = self._pg_pool.getconn()
            conn.autocommit = False
            return conn, True
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn, False

    def _release(self, conn: Any, is_pg: bool) -> None:
        if is_pg:
            self._pg_pool.putconn(conn)
        else:
            conn.close()

    def _adapt_sql(self, sql: str, is_pg: bool) -> str:
        return sql.replace("?", "%s") if is_pg else sql

    def _exec(
        self,
        conn: Any,
        is_pg: bool,
        sql: str,
        params: Sequence[Any] = (),
        *,
        fetchone: bool = False,
        fetchall: bool = False,
    ) -> Any:
        q = self._adapt_sql(sql, is_pg)
        if is_pg:
            cur = conn.cursor(cursor_factory=RealDictCursor)
            cur.execute(q, params)
            if fetchone:
                row = cur.fetchone()
                cur.close()
                return dict(row) if row else None
            if fetchall:
                rows = [dict(r) for r in cur.fetchall()]
                cur.close()
                return rows
            cur.close()
            return cur
        cur = conn.execute(q, params)
        if fetchone:
            row = cur.fetchone()
            return dict(row) if row else None
        if fetchall:
            return [dict(r) for r in cur.fetchall()]
        return cur

    def _init_schema(self) -> None:
        serial_pk = "SERIAL PRIMARY KEY" if self.backend_name == "postgres" else "INTEGER PRIMARY KEY AUTOINCREMENT"
        double_t = "DOUBLE PRECISION" if self.backend_name == "postgres" else "REAL"
        stmts = [
            f"""
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'operator',
                permission_mode TEXT NOT NULL DEFAULT 'ask-on-write',
                session_id TEXT NOT NULL,
                task TEXT NOT NULL,
                status TEXT NOT NULL,
                worker_id TEXT DEFAULT '',
                lease_owner TEXT DEFAULT '',
                lease_expires_at {double_t},
                heartbeat_at TEXT DEFAULT '',
                idempotency_key TEXT DEFAULT '',
                checkpoint_step INTEGER NOT NULL DEFAULT 0,
                total_steps INTEGER NOT NULL DEFAULT 3,
                partial_state_json TEXT NOT NULL DEFAULT '{{}}',
                result_json TEXT NOT NULL DEFAULT '{{}}',
                error TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS job_side_effects (
                idempotency_key TEXT PRIMARY KEY,
                job_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                step INTEGER NOT NULL,
                effect_type TEXT NOT NULL,
                result_json TEXT NOT NULL,
                ts TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS job_events (
                id {serial_pk},
                job_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                ts TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS usage_ledger (
                id {serial_pk},
                tenant_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                job_id TEXT DEFAULT '',
                task_type TEXT NOT NULL,
                route_tier TEXT DEFAULT '',
                routing_reason TEXT DEFAULT '',
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                cached_tokens INTEGER NOT NULL DEFAULT 0,
                cost_usd {double_t} NOT NULL DEFAULT 0.0,
                latency_ms {double_t} NOT NULL DEFAULT 0.0,
                success INTEGER NOT NULL DEFAULT 1,
                tool_errors INTEGER NOT NULL DEFAULT 0,
                failover_used INTEGER NOT NULL DEFAULT 0,
                release_version TEXT DEFAULT 'v1.0.0',
                ts TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS shadow_comparisons (
                id {serial_pk},
                request_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                active_version TEXT NOT NULL,
                shadow_version TEXT NOT NULL,
                active_model TEXT NOT NULL,
                shadow_model TEXT NOT NULL,
                active_latency_ms {double_t} NOT NULL DEFAULT 0.0,
                shadow_latency_ms {double_t} NOT NULL DEFAULT 0.0,
                active_cost_usd {double_t} NOT NULL DEFAULT 0.0,
                shadow_cost_usd {double_t} NOT NULL DEFAULT 0.0,
                active_success INTEGER NOT NULL DEFAULT 1,
                shadow_success INTEGER NOT NULL DEFAULT 1,
                shadow_eval_score {double_t} NOT NULL DEFAULT 0.0,
                write_ops_blocked INTEGER NOT NULL DEFAULT 1,
                error TEXT DEFAULT '',
                ts TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS online_evals (
                id {serial_pk},
                request_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                task_type TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                latency_ms {double_t} NOT NULL DEFAULT 0.0,
                passed INTEGER NOT NULL DEFAULT 1,
                score {double_t} NOT NULL DEFAULT 1.0,
                reasons_json TEXT NOT NULL DEFAULT '[]',
                ts TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS user_feedback (
                id {serial_pk},
                tenant_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                prompt TEXT NOT NULL,
                response TEXT NOT NULL,
                rating INTEGER NOT NULL,
                passed INTEGER NOT NULL,
                comment TEXT DEFAULT '',
                ts TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS shared_kv (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL,
                expires_at {double_t}
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS rate_counters (
                k TEXT PRIMARY KEY,
                window_end {double_t} NOT NULL,
                cnt INTEGER NOT NULL DEFAULT 0
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS revoked_tokens (
                token_hash TEXT PRIMARY KEY,
                revoked_at TEXT NOT NULL,
                reason TEXT DEFAULT ''
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS tenant_memories (
                tenant_id TEXT NOT NULL,
                customer_slug TEXT NOT NULL,
                customer_name TEXT NOT NULL,
                data_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (tenant_id, customer_slug)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS tenant_documents (
                tenant_id TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                text_body TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (tenant_id, doc_id)
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS releases (
                seq {serial_pk},
                version TEXT UNIQUE NOT NULL,
                config_json TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """,
        ]
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                for sql in stmts:
                    self._exec(conn, is_pg, sql)
                # Forward-compatible migration for existing SQLite platform.db missing new columns
                if not is_pg:
                    cols = {r["name"] for r in self._exec(conn, False, "PRAGMA table_info(jobs)", fetchall=True)}
                    if "role" not in cols:
                        self._exec(conn, False, "ALTER TABLE jobs ADD COLUMN role TEXT NOT NULL DEFAULT 'operator'")
                    if "permission_mode" not in cols:
                        self._exec(
                            conn,
                            False,
                            "ALTER TABLE jobs ADD COLUMN permission_mode TEXT NOT NULL DEFAULT 'ask-on-write'",
                        )
                    if "lease_owner" not in cols:
                        self._exec(conn, False, "ALTER TABLE jobs ADD COLUMN lease_owner TEXT DEFAULT ''")
                    if "lease_expires_at" not in cols:
                        self._exec(conn, False, "ALTER TABLE jobs ADD COLUMN lease_expires_at REAL")
                    if "heartbeat_at" not in cols:
                        self._exec(conn, False, "ALTER TABLE jobs ADD COLUMN heartbeat_at TEXT DEFAULT ''")
                    if "idempotency_key" not in cols:
                        self._exec(conn, False, "ALTER TABLE jobs ADD COLUMN idempotency_key TEXT DEFAULT ''")
                    u_cols = {r["name"] for r in self._exec(conn, False, "PRAGMA table_info(usage_ledger)", fetchall=True)}
                    if "route_tier" not in u_cols:
                        self._exec(conn, False, "ALTER TABLE usage_ledger ADD COLUMN route_tier TEXT DEFAULT ''")
                    if "routing_reason" not in u_cols:
                        self._exec(conn, False, "ALTER TABLE usage_ledger ADD COLUMN routing_reason TEXT DEFAULT ''")
                conn.commit()
            finally:
                self._release(conn, is_pg)

    # -------------------------------------------------------------------------
    # Shared KV & Rate Counter Primitives (Postgres / SQLite backing)
    # -------------------------------------------------------------------------

    def kv_set(self, key: str, value: str, ttl_seconds: Optional[int] = None) -> None:
        exp = (time.time() + ttl_seconds) if ttl_seconds else None
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                self._exec(
                    conn,
                    is_pg,
                    "INSERT INTO shared_kv (k, v, expires_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(k) DO UPDATE SET v = excluded.v, expires_at = excluded.expires_at",
                    (key, value, exp),
                )
                conn.commit()
            finally:
                self._release(conn, is_pg)

    def kv_get(self, key: str) -> Optional[str]:
        now = time.time()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                row = self._exec(conn, is_pg, "SELECT v, expires_at FROM shared_kv WHERE k = ?", (key,), fetchone=True)
                if not row:
                    return None
                if row["expires_at"] is not None and now >= float(row["expires_at"]):
                    self._exec(conn, is_pg, "DELETE FROM shared_kv WHERE k = ?", (key,))
                    conn.commit()
                    return None
                return str(row["v"])
            finally:
                self._release(conn, is_pg)

    def kv_delete(self, key: str) -> None:
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                self._exec(conn, is_pg, "DELETE FROM shared_kv WHERE k = ?", (key,))
                conn.commit()
            finally:
                self._release(conn, is_pg)

    def kv_incr_window(self, key: str, window_seconds: int = 60) -> int:
        now = time.time()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                row = self._exec(
                    conn, is_pg, "SELECT window_end, cnt FROM rate_counters WHERE k = ?", (key,), fetchone=True
                )
                if not row or now >= float(row["window_end"]):
                    nxt = 1
                    win_end = now + max(1, int(window_seconds))
                    self._exec(
                        conn,
                        is_pg,
                        "INSERT INTO rate_counters (k, window_end, cnt) VALUES (?, ?, ?) "
                        "ON CONFLICT(k) DO UPDATE SET window_end = excluded.window_end, cnt = excluded.cnt",
                        (key, win_end, nxt),
                    )
                else:
                    nxt = int(row["cnt"]) + 1
                    self._exec(conn, is_pg, "UPDATE rate_counters SET cnt = ? WHERE k = ?", (nxt, key))
                conn.commit()
                return nxt
            finally:
                self._release(conn, is_pg)

    # -------------------------------------------------------------------------
    # Hardened Token & OIDC Authentication, Expiry, Revocation, and Rotation
    # -------------------------------------------------------------------------

    def register_token(self, principal: TenantPrincipal) -> None:
        self._tokens[principal.token] = principal

    def is_token_fingerprint_revoked(self, fp: str) -> bool:
        if not fp:
            return False
        if self.shared_state is not None:
            if self.shared_state.get_json("revoked_token", fp):
                return True
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                row = self._exec(
                    conn,
                    is_pg,
                    "SELECT token_hash FROM revoked_tokens WHERE token_hash = ?",
                    (fp,),
                    fetchone=True,
                )
                return row is not None
            finally:
                self._release(conn, is_pg)

    def is_token_revoked(self, token_or_id: str) -> bool:
        return self.is_token_fingerprint_revoked(_token_fingerprint(token_or_id))

    def revoke_token(self, token_or_id: str, reason: str = "revoked") -> None:
        fp = _token_fingerprint(token_or_id)
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._tokens.pop(token_or_id, None)
            conn, is_pg = self._acquire()
            try:
                self._exec(
                    conn,
                    is_pg,
                    "INSERT INTO revoked_tokens (token_hash, revoked_at, reason) VALUES (?, ?, ?) "
                    "ON CONFLICT(token_hash) DO NOTHING",
                    (fp, now, reason),
                )
                conn.commit()
            finally:
                self._release(conn, is_pg)
        if self.shared_state is not None:
            self.shared_state.set_json("revoked_token", fp, {"revoked_at": now, "reason": reason}, ttl_seconds=86400 * 30)

    def rotate_token(self, old_token: str, ttl_seconds: int = 86400) -> TenantPrincipal:
        current = self.authenticate(old_token)
        if current is None:
            raise ValueError("Cannot rotate an invalid, expired, or revoked token.")
        new_tok = f"mdk_rot_{secrets.token_urlsafe(24)}"
        new_principal = TenantPrincipal(
            token=new_tok,
            user_id=current.user_id,
            tenant_id=current.tenant_id,
            role=current.role,
            permission_mode=current.permission_mode,
            tenant_budget_usd=current.tenant_budget_usd,
            expires_at=time.time() + max(60, int(ttl_seconds)),
            token_id=new_tok,
        )
        self.register_token(new_principal)
        self.revoke_token(old_token, reason="rotated")
        if current.token_id and current.token_id != old_token:
            self.revoke_token(current.token_id, reason="rotated")
        return new_principal

    def authenticate(self, auth_header: Optional[str]) -> Optional[TenantPrincipal]:
        if not auth_header:
            return None
        parts = auth_header.strip().split(" ", 1)
        token = parts[1].strip() if len(parts) == 2 and parts[0].lower() == "bearer" else auth_header.strip()
        if not token:
            return None

        # 1. Try OIDC / JWT validation first if configured and formatted as a JWT
        if token.count(".") == 2 and self.oidc_validator.configured:
            jwt_principal = self.oidc_validator.verify(token)
            if jwt_principal is None:
                return None
            if jwt_principal.is_expired():
                return None
            if self.is_token_revoked(jwt_principal.token_id or token):
                return None
            return jwt_principal

        # 2. Constant-time lookup across configured API tokens
        matched: Optional[TenantPrincipal] = None
        for known_tok, principal in list(self._tokens.items()):
            if hmac.compare_digest(token, known_tok):
                matched = principal
        if matched is None:
            return None
        if matched.is_expired():
            return None
        if self.is_token_revoked(token) or (matched.token_id and self.is_token_revoked(matched.token_id)):
            return None
        return matched

    # -------------------------------------------------------------------------
    # Shared Tenant Partition Storage (Postgres / Shared SQL)
    # -------------------------------------------------------------------------

    def write_tenant_memory(self, tenant_id: str, customer: str, key: str, value: str) -> Dict[str, Any]:
        from challenges.ch09_context_memory.memory_store import _slugify_customer, check_memory_safety

        violation = check_memory_safety(key, value)
        if violation:
            return {"ok": False, "error": violation, "tenant_id": tenant_id}
        slug = _slugify_customer(customer)
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                row = self._exec(
                    conn,
                    is_pg,
                    "SELECT data_json FROM tenant_memories WHERE tenant_id = ? AND customer_slug = ?",
                    (tenant_id, slug),
                    fetchone=True,
                )
                data = json.loads(row["data_json"]) if row else {"customer": customer, "facts": {}}
                data["customer"] = customer
                data.setdefault("facts", {})[key] = value
                data["updated_at"] = now
                self._exec(
                    conn,
                    is_pg,
                    "INSERT INTO tenant_memories (tenant_id, customer_slug, customer_name, data_json, updated_at) "
                    "VALUES (?, ?, ?, ?, ?) ON CONFLICT(tenant_id, customer_slug) DO UPDATE SET "
                    "customer_name = excluded.customer_name, data_json = excluded.data_json, updated_at = excluded.updated_at",
                    (tenant_id, slug, customer, json.dumps(data, ensure_ascii=False), now),
                )
                conn.commit()
            finally:
                self._release(conn, is_pg)
        return {"ok": True, "tenant_id": tenant_id, "customer": customer, "key": key, "value": value}

    def read_tenant_memory(self, tenant_id: str, customer: str) -> Dict[str, Any]:
        from challenges.ch09_context_memory.memory_store import _slugify_customer

        slug = _slugify_customer(customer)
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                row = self._exec(
                    conn,
                    is_pg,
                    "SELECT data_json FROM tenant_memories WHERE tenant_id = ? AND customer_slug = ?",
                    (tenant_id, slug),
                    fetchone=True,
                )
            finally:
                self._release(conn, is_pg)
        if not row:
            return {"ok": True, "found": False, "customer": customer, "facts": {}, "tenant_id": tenant_id}
        data = json.loads(row["data_json"])
        return {"ok": True, "found": True, "tenant_id": tenant_id, **data}

    def ingest_tenant_document(
        self, tenant_id: str, doc_id: str, text: str, metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                self._exec(
                    conn,
                    is_pg,
                    "INSERT INTO tenant_documents (tenant_id, doc_id, text_body, metadata_json, updated_at) "
                    "VALUES (?, ?, ?, ?, ?) ON CONFLICT(tenant_id, doc_id) DO UPDATE SET "
                    "text_body = excluded.text_body, metadata_json = excluded.metadata_json, updated_at = excluded.updated_at",
                    (tenant_id, doc_id, text, json.dumps(metadata or {}, ensure_ascii=False), now),
                )
                cnt_row = self._exec(
                    conn,
                    is_pg,
                    "SELECT COUNT(*) AS cnt FROM tenant_documents WHERE tenant_id = ?",
                    (tenant_id,),
                    fetchone=True,
                )
                conn.commit()
            finally:
                self._release(conn, is_pg)
        return {"ok": True, "tenant_id": tenant_id, "doc_id": doc_id, "count": int((cnt_row or {}).get("cnt", 0))}

    def list_tenant_documents(self, tenant_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                rows = self._exec(
                    conn,
                    is_pg,
                    "SELECT tenant_id, doc_id, text_body, metadata_json FROM tenant_documents WHERE tenant_id = ?",
                    (tenant_id,),
                    fetchall=True,
                )
            finally:
                self._release(conn, is_pg)
        return [
            {
                "doc_id": r["doc_id"],
                "tenant_id": r["tenant_id"],
                "text": r["text_body"],
                "metadata": json.loads(r["metadata_json"] or "{}"),
            }
            for r in rows
        ]

    # -------------------------------------------------------------------------
    # Shared Releases Storage (Postgres / Shared SQL)
    # -------------------------------------------------------------------------

    def save_release(self, rel_data: Dict[str, Any], make_active: bool = True) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                if make_active:
                    self._exec(conn, is_pg, "UPDATE releases SET is_active = 0 WHERE is_active = 1")
                self._exec(
                    conn,
                    is_pg,
                    "INSERT INTO releases (version, config_json, is_active, created_at) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(version) DO UPDATE SET config_json = excluded.config_json, is_active = excluded.is_active",
                    (rel_data["version"], json.dumps(rel_data, ensure_ascii=False), 1 if make_active else 0, now),
                )
                conn.commit()
            finally:
                self._release(conn, is_pg)

    def get_active_release_record(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                row = self._exec(
                    conn,
                    is_pg,
                    "SELECT config_json FROM releases WHERE is_active = 1 ORDER BY seq DESC LIMIT 1",
                    fetchone=True,
                )
            finally:
                self._release(conn, is_pg)
        return json.loads(row["config_json"]) if row else None

    def get_release_history(self) -> List[Dict[str, Any]]:
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                rows = self._exec(conn, is_pg, "SELECT config_json FROM releases ORDER BY seq ASC", fetchall=True)
            finally:
                self._release(conn, is_pg)
        return [json.loads(r["config_json"]) for r in rows]

    def rollback_release_record(self) -> Dict[str, Any]:
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                rows = self._exec(conn, is_pg, "SELECT seq, version, config_json FROM releases ORDER BY seq ASC", fetchall=True)
                if len(rows) < 2:
                    cur = json.loads(rows[-1]["config_json"]) if rows else {"version": "v1.0.0"}
                    return {"rolled_back": False, "active_version": cur["version"], "message": "No previous release in history."}
                rolled_from = rows[-1]
                target = rows[-2]
                self._exec(conn, is_pg, "DELETE FROM releases WHERE seq = ?", (rolled_from["seq"],))
                self._exec(conn, is_pg, "UPDATE releases SET is_active = 1 WHERE seq = ?", (target["seq"],))
                conn.commit()
                return {
                    "rolled_back": True,
                    "from_version": rolled_from["version"],
                    "active_version": target["version"],
                }
            finally:
                self._release(conn, is_pg)

    # -------------------------------------------------------------------------
    # Background Jobs & Event Log (Survive Worker Restarts / Multi-Replica)
    # -------------------------------------------------------------------------

    def submit_job(
        self,
        principal: TenantPrincipal,
        task: str,
        session_id: Optional[str] = None,
        total_steps: int = 3,
        job_id: Optional[str] = None,
        idempotency_key: str = "",
    ) -> str:
        sid = session_id or f"sess_{uuid.uuid4().hex[:8]}"
        idem = str(idempotency_key or "").strip()
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                if idem:
                    existing = self._exec(
                        conn,
                        is_pg,
                        "SELECT job_id FROM jobs WHERE tenant_id = ? AND idempotency_key = ? AND status != 'failed' LIMIT 1",
                        (principal.tenant_id, idem),
                        fetchone=True,
                    )
                    if existing:
                        return str(existing["job_id"])

                jid = job_id or f"job_{uuid.uuid4().hex[:10]}"
                self._exec(
                    conn,
                    is_pg,
                    """
                    INSERT INTO jobs (job_id, tenant_id, user_id, role, permission_mode, session_id, task, status, idempotency_key, total_steps, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?)
                    """,
                    (
                        jid,
                        principal.tenant_id,
                        principal.user_id,
                        principal.role,
                        principal.permission_mode,
                        sid,
                        task,
                        idem,
                        total_steps,
                        now,
                        now,
                    ),
                )
                self._exec(
                    conn,
                    is_pg,
                    "INSERT INTO job_events (job_id, tenant_id, event_type, payload_json, ts) VALUES (?, ?, 'job_queued', ?, ?)",
                    (jid, principal.tenant_id, json.dumps({"task": task, "total_steps": total_steps, "idempotency_key": idem}), now),
                )
                conn.commit()
            finally:
                self._release(conn, is_pg)
        return jid

    def claim_next_unfinished_job(
        self,
        worker_id: str,
        lease_seconds: float = 30.0,
    ) -> Optional[Dict[str, Any]]:
        """Atomically claim queued OR lease-expired running jobs using PostgreSQL FOR UPDATE SKIP LOCKED."""
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        now_ts = now_dt.timestamp()
        lease_exp = now_ts + max(0.05, float(lease_seconds))
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                select_sql = (
                    "SELECT * FROM jobs "
                    "WHERE status = 'queued' "
                    "OR (status = 'running' AND (lease_expires_at IS NULL OR lease_expires_at <= ?)) "
                    "ORDER BY created_at ASC LIMIT 1"
                )
                if is_pg:
                    select_sql += " FOR UPDATE SKIP LOCKED"
                row = self._exec(conn, is_pg, select_sql, (now_ts,), fetchone=True)
                if not row:
                    return None
                reclaimed = str(row["status"]) == "running"
                cur = self._exec(
                    conn,
                    is_pg,
                    "UPDATE jobs SET status = 'running', worker_id = ?, lease_owner = ?, lease_expires_at = ?, "
                    "heartbeat_at = ?, updated_at = ? "
                    "WHERE job_id = ? AND (status = 'queued' OR lease_expires_at IS NULL OR lease_expires_at <= ?)",
                    (worker_id, worker_id, lease_exp, now_iso, now_iso, row["job_id"], now_ts),
                )
                if hasattr(cur, "rowcount") and cur.rowcount == 0:
                    conn.rollback()
                    return None
                ev_type = "job_lease_reclaimed" if reclaimed else "job_lease_claimed"
                self._exec(
                    conn,
                    is_pg,
                    "INSERT INTO job_events (job_id, tenant_id, event_type, payload_json, ts) VALUES (?, ?, ?, ?, ?)",
                    (
                        row["job_id"],
                        row["tenant_id"],
                        ev_type,
                        json.dumps({"worker_id": worker_id, "lease_expires_at": lease_exp, "reclaimed": reclaimed}),
                        now_iso,
                    ),
                )
                conn.commit()
                claimed = dict(row)
                claimed["status"] = "running"
                claimed["worker_id"] = worker_id
                claimed["lease_owner"] = worker_id
                claimed["lease_expires_at"] = lease_exp
                return claimed
            finally:
                self._release(conn, is_pg)

    def renew_job_lease(self, job_id: str, worker_id: str, lease_seconds: float = 30.0) -> bool:
        """Heartbeat & extend an active worker's lease; returns False if lease was lost/expired."""
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        lease_exp = now_dt.timestamp() + max(0.05, float(lease_seconds))
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                cur = self._exec(
                    conn,
                    is_pg,
                    "UPDATE jobs SET lease_expires_at = ?, heartbeat_at = ?, updated_at = ? "
                    "WHERE job_id = ? AND status = 'running' AND lease_owner = ?",
                    (lease_exp, now_iso, now_iso, job_id, worker_id),
                )
                ok = True if not hasattr(cur, "rowcount") else cur.rowcount > 0
                conn.commit()
                return ok
            finally:
                self._release(conn, is_pg)

    def get_step_side_effect(self, idempotency_key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                row = self._exec(
                    conn,
                    is_pg,
                    "SELECT result_json FROM job_side_effects WHERE idempotency_key = ?",
                    (idempotency_key,),
                    fetchone=True,
                )
            finally:
                self._release(conn, is_pg)
        return json.loads(row["result_json"]) if row else None

    def record_idempotent_step_effect(
        self,
        idempotency_key: str,
        job_id: str,
        tenant_id: str,
        step: int,
        effect_type: str,
        result: Dict[str, Any],
    ) -> bool:
        """Record a step's irreversible/side-effect result once; returns True if newly inserted, False if duplicate."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                existing = self._exec(
                    conn,
                    is_pg,
                    "SELECT idempotency_key FROM job_side_effects WHERE idempotency_key = ?",
                    (idempotency_key,),
                    fetchone=True,
                )
                if existing:
                    return False
                self._exec(
                    conn,
                    is_pg,
                    "INSERT INTO job_side_effects (idempotency_key, job_id, tenant_id, step, effect_type, result_json, ts) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(idempotency_key) DO NOTHING",
                    (idempotency_key, job_id, tenant_id, int(step), effect_type, json.dumps(result, ensure_ascii=False), now),
                )
                conn.commit()
                return True
            finally:
                self._release(conn, is_pg)

    def update_job_progress(
        self,
        job_id: str,
        tenant_id: str,
        checkpoint_step: int,
        partial_state: Dict[str, Any],
        event_type: str = "job_step_checkpoint",
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                self._exec(
                    conn,
                    is_pg,
                    "UPDATE jobs SET checkpoint_step = ?, partial_state_json = ?, updated_at = ? WHERE job_id = ?",
                    (checkpoint_step, json.dumps(partial_state, ensure_ascii=False), now, job_id),
                )
                self._exec(
                    conn,
                    is_pg,
                    "INSERT INTO job_events (job_id, tenant_id, event_type, payload_json, ts) VALUES (?, ?, ?, ?, ?)",
                    (job_id, tenant_id, event_type, json.dumps({"step": checkpoint_step, **partial_state}), now),
                )
                conn.commit()
            finally:
                self._release(conn, is_pg)

    def pause_job_for_approval(self, job_id: str, tenant_id: str, approval_payload: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                self._exec(
                    conn,
                    is_pg,
                    "UPDATE jobs SET status = 'awaiting_approval', lease_owner = '', lease_expires_at = NULL, "
                    "partial_state_json = ?, updated_at = ? WHERE job_id = ?",
                    (json.dumps(approval_payload, ensure_ascii=False), now, job_id),
                )
                self._exec(
                    conn,
                    is_pg,
                    "INSERT INTO job_events (job_id, tenant_id, event_type, payload_json, ts) VALUES (?, ?, 'awaiting_approval', ?, ?)",
                    (job_id, tenant_id, json.dumps(approval_payload), now),
                )
                conn.commit()
            finally:
                self._release(conn, is_pg)

    def resume_approved_job(self, job_id: str, tenant_id: str, state: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                self._exec(
                    conn,
                    is_pg,
                    "UPDATE jobs SET status = 'queued', lease_owner = '', lease_expires_at = NULL, "
                    "partial_state_json = ?, updated_at = ? WHERE job_id = ? AND tenant_id = ?",
                    (json.dumps(state, ensure_ascii=False), now, job_id, tenant_id),
                )
                conn.commit()
            finally:
                self._release(conn, is_pg)

    def complete_job(self, job_id: str, tenant_id: str, result: Dict[str, Any], status: str = "completed") -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                self._exec(
                    conn,
                    is_pg,
                    "UPDATE jobs SET status = ?, lease_owner = '', lease_expires_at = NULL, result_json = ?, updated_at = ? WHERE job_id = ?",
                    (status, json.dumps(result, ensure_ascii=False), now, job_id),
                )
                self._exec(
                    conn,
                    is_pg,
                    "INSERT INTO job_events (job_id, tenant_id, event_type, payload_json, ts) VALUES (?, ?, 'job_finished', ?, ?)",
                    (job_id, tenant_id, json.dumps({"status": status, **result}), now),
                )
                conn.commit()
            finally:
                self._release(conn, is_pg)

    def fail_job(self, job_id: str, tenant_id: str, error: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                self._exec(
                    conn,
                    is_pg,
                    "UPDATE jobs SET status = 'failed', error = ?, updated_at = ? WHERE job_id = ?",
                    (error, now, job_id),
                )
                self._exec(
                    conn,
                    is_pg,
                    "INSERT INTO job_events (job_id, tenant_id, event_type, payload_json, ts) VALUES (?, ?, 'job_failed', ?, ?)",
                    (job_id, tenant_id, json.dumps({"error": error}), now),
                )
                conn.commit()
            finally:
                self._release(conn, is_pg)

    @staticmethod
    def _hydrate_job_row(row: Dict[str, Any], mask_user: bool = False) -> Dict[str, Any]:
        d = dict(row)
        if mask_user:
            d["user_masked"] = mask_user_id(d.pop("user_id", ""))
        d["partial_state"] = json.loads(d.pop("partial_state_json") or "{}")
        d["result"] = json.loads(d.pop("result_json") or "{}")
        return d

    def get_job(self, job_id: str, tenant_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                if tenant_id:
                    row = self._exec(
                        conn,
                        is_pg,
                        "SELECT * FROM jobs WHERE job_id = ? AND tenant_id = ?",
                        (job_id, tenant_id),
                        fetchone=True,
                    )
                else:
                    row = self._exec(conn, is_pg, "SELECT * FROM jobs WHERE job_id = ?", (job_id,), fetchone=True)
                if not row:
                    return None
                return self._hydrate_job_row(row, mask_user=False)
            finally:
                self._release(conn, is_pg)

    def list_jobs(self, tenant_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 200))
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                if tenant_id:
                    rows = self._exec(
                        conn,
                        is_pg,
                        "SELECT * FROM jobs WHERE tenant_id = ? ORDER BY updated_at DESC LIMIT ?",
                        (tenant_id, safe_limit),
                        fetchall=True,
                    )
                else:
                    rows = self._exec(
                        conn,
                        is_pg,
                        "SELECT * FROM jobs ORDER BY updated_at DESC LIMIT ?",
                        (safe_limit,),
                        fetchall=True,
                    )
                return [self._hydrate_job_row(r, mask_user=True) for r in rows]
            finally:
                self._release(conn, is_pg)

    def get_job_events(self, job_id: str, tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                q = "SELECT * FROM job_events WHERE job_id = ?"
                params: List[Any] = [job_id]
                if tenant_id:
                    q += " AND tenant_id = ?"
                    params.append(tenant_id)
                q += " ORDER BY id ASC"
                rows = self._exec(conn, is_pg, q, params, fetchall=True)
                return [
                    {
                        "id": r["id"],
                        "job_id": r["job_id"],
                        "event_type": r["event_type"],
                        "payload": json.loads(r["payload_json"]),
                        "ts": r["ts"],
                    }
                    for r in rows
                ]
            finally:
                self._release(conn, is_pg)

    # -------------------------------------------------------------------------
    # Usage Ledger, Per-Tenant Cost Report & Observability Dashboards
    # -------------------------------------------------------------------------

    def record_usage(
        self,
        tenant_id: str,
        user_id: str,
        session_id: str,
        task_type: str,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int,
        cost_usd: float,
        latency_ms: float,
        success: bool = True,
        tool_errors: int = 0,
        failover_used: bool = False,
        job_id: str = "",
        release_version: str = "v1.0.0",
        route_tier: str = "",
        routing_reason: str = "",
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                self._exec(
                    conn,
                    is_pg,
                    """
                    INSERT INTO usage_ledger
                    (tenant_id, user_id, session_id, job_id, task_type, route_tier, routing_reason, provider, model, input_tokens, output_tokens, cached_tokens, cost_usd, latency_ms, success, tool_errors, failover_used, release_version, ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tenant_id,
                        user_id,
                        session_id,
                        job_id,
                        task_type,
                        route_tier,
                        routing_reason,
                        provider,
                        model,
                        int(input_tokens),
                        int(output_tokens),
                        int(cached_tokens),
                        float(cost_usd),
                        float(latency_ms),
                        1 if success else 0,
                        int(tool_errors),
                        1 if failover_used else 0,
                        release_version,
                        now,
                    ),
                )
                conn.commit()
            finally:
                self._release(conn, is_pg)

    def get_tenant_spend(self, tenant_id: str) -> float:
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                row = self._exec(
                    conn,
                    is_pg,
                    "SELECT COALESCE(SUM(cost_usd), 0.0) AS spend FROM usage_ledger WHERE tenant_id = ?",
                    (tenant_id,),
                    fetchone=True,
                )
                return float((row or {}).get("spend") or 0.0)
            finally:
                self._release(conn, is_pg)

    def build_per_tenant_cost_report(self) -> List[Dict[str, Any]]:
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                return self._exec(
                    conn,
                    is_pg,
                    """
                    SELECT tenant_id,
                           COUNT(*) AS requests,
                           SUM(input_tokens) AS input_tokens,
                           SUM(output_tokens) AS output_tokens,
                           SUM(cached_tokens) AS cached_tokens,
                           ROUND(SUM(CAST(cost_usd AS NUMERIC)), 6) AS total_cost_usd,
                           SUM(failover_used) AS failovers
                    FROM usage_ledger
                    GROUP BY tenant_id
                    ORDER BY total_cost_usd DESC, tenant_id ASC
                    """
                    if is_pg
                    else """
                    SELECT tenant_id,
                           COUNT(*) AS requests,
                           SUM(input_tokens) AS input_tokens,
                           SUM(output_tokens) AS output_tokens,
                           SUM(cached_tokens) AS cached_tokens,
                           ROUND(SUM(cost_usd), 6) AS total_cost_usd,
                           SUM(failover_used) AS failovers
                    FROM usage_ledger
                    GROUP BY tenant_id
                    ORDER BY total_cost_usd DESC, tenant_id ASC
                    """,
                    fetchall=True,
                )
            finally:
                self._release(conn, is_pg)

    # -------------------------------------------------------------------------
    # Shadow Comparisons & Online Evaluation Sampling
    # -------------------------------------------------------------------------

    def record_shadow_comparison(
        self,
        request_id: str,
        tenant_id: str,
        active_version: str,
        shadow_version: str,
        active_model: str,
        shadow_model: str,
        active_latency_ms: float,
        shadow_latency_ms: float,
        active_cost_usd: float,
        shadow_cost_usd: float,
        active_success: bool,
        shadow_success: bool,
        shadow_eval_score: float,
        write_ops_blocked: bool = True,
        error: str = "",
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                self._exec(
                    conn,
                    is_pg,
                    """
                    INSERT INTO shadow_comparisons
                    (request_id, tenant_id, active_version, shadow_version, active_model, shadow_model,
                     active_latency_ms, shadow_latency_ms, active_cost_usd, shadow_cost_usd,
                     active_success, shadow_success, shadow_eval_score, write_ops_blocked, error, ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        request_id,
                        tenant_id,
                        active_version,
                        shadow_version,
                        active_model,
                        shadow_model,
                        float(active_latency_ms),
                        float(shadow_latency_ms),
                        float(active_cost_usd),
                        float(shadow_cost_usd),
                        1 if active_success else 0,
                        1 if shadow_success else 0,
                        float(shadow_eval_score),
                        1 if write_ops_blocked else 0,
                        error,
                        now,
                    ),
                )
                conn.commit()
            finally:
                self._release(conn, is_pg)

    def build_shadow_comparison_report(self) -> Dict[str, Any]:
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                rows = self._exec(conn, is_pg, "SELECT * FROM shadow_comparisons ORDER BY id DESC LIMIT 200", fetchall=True)
            finally:
                self._release(conn, is_pg)
        if not rows:
            return {"total_comparisons": 0, "write_ops_blocked_all": True, "comparisons": []}
        n = len(rows)
        return {
            "total_comparisons": n,
            "active_avg_latency_ms": round(sum(float(r["active_latency_ms"]) for r in rows) / n, 2),
            "shadow_avg_latency_ms": round(sum(float(r["shadow_latency_ms"]) for r in rows) / n, 2),
            "active_total_cost_usd": round(sum(float(r["active_cost_usd"]) for r in rows), 6),
            "shadow_total_cost_usd": round(sum(float(r["shadow_cost_usd"]) for r in rows), 6),
            "active_error_rate": round(1.0 - sum(int(r["active_success"]) for r in rows) / n, 4),
            "shadow_error_rate": round(1.0 - sum(int(r["shadow_success"]) for r in rows) / n, 4),
            "shadow_avg_eval_score": round(sum(float(r["shadow_eval_score"]) for r in rows) / n, 4),
            "write_ops_blocked_all": all(int(r["write_ops_blocked"]) == 1 for r in rows),
            "latest_shadow_version": rows[0]["shadow_version"],
            "comparisons": rows[:20],
        }

    def record_online_eval(
        self,
        request_id: str,
        tenant_id: str,
        task_type: str,
        provider: str,
        model: str,
        latency_ms: float,
        passed: bool,
        score: float,
        reasons: List[str],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                self._exec(
                    conn,
                    is_pg,
                    """
                    INSERT INTO online_evals
                    (request_id, tenant_id, task_type, provider, model, latency_ms, passed, score, reasons_json, ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        request_id,
                        tenant_id,
                        task_type,
                        provider,
                        model,
                        float(latency_ms),
                        1 if passed else 0,
                        float(score),
                        json.dumps(reasons),
                        now,
                    ),
                )
                conn.commit()
            finally:
                self._release(conn, is_pg)

    def build_online_eval_summary(self) -> Dict[str, Any]:
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                rows = self._exec(conn, is_pg, "SELECT * FROM online_evals ORDER BY id DESC LIMIT 200", fetchall=True)
            finally:
                self._release(conn, is_pg)
        if not rows:
            return {"sampled_count": 0, "pass_rate": 1.0, "avg_score": 1.0, "recent": []}
        n = len(rows)
        return {
            "sampled_count": n,
            "pass_rate": round(sum(int(r["passed"]) for r in rows) / n, 4),
            "avg_score": round(sum(float(r["score"]) for r in rows) / n, 4),
            "recent": [
                {
                    "request_id": r["request_id"],
                    "tenant_id": r["tenant_id"],
                    "task_type": r["task_type"],
                    "model": r["model"],
                    "passed": bool(r["passed"]),
                    "score": r["score"],
                    "reasons": json.loads(r["reasons_json"] or "[]"),
                    "ts": r["ts"],
                }
                for r in rows[:15]
            ],
        }

    def build_observability_dashboard(
        self,
        p95_alert_ms: Optional[float] = None,
        error_rate_alert: Optional[float] = None,
        tool_error_rate_alert: Optional[float] = None,
        cost_per_task_alert_usd: Optional[float] = None,
    ) -> Dict[str, Any]:
        p95_thresh = float(p95_alert_ms if p95_alert_ms is not None else os.getenv("DESK_ALERT_P95_MS", "5000.0"))
        err_thresh = float(error_rate_alert if error_rate_alert is not None else os.getenv("DESK_ALERT_ERROR_RATE", "0.05"))
        tool_err_thresh = float(tool_error_rate_alert if tool_error_rate_alert is not None else os.getenv("DESK_ALERT_TOOL_ERROR_RATE", "0.10"))
        cost_thresh = float(cost_per_task_alert_usd if cost_per_task_alert_usd is not None else os.getenv("DESK_ALERT_COST_PER_TASK_USD", "0.10"))

        with self._lock:
            conn, is_pg = self._acquire()
            try:
                rows = self._exec(conn, is_pg, "SELECT * FROM usage_ledger ORDER BY id ASC", fetchall=True)
            finally:
                self._release(conn, is_pg)

        latencies = sorted(float(r["latency_ms"]) for r in rows)
        n = len(rows)

        def _pct(p: float) -> float:
            if not latencies:
                return 0.0
            idx = min(len(latencies) - 1, max(0, math.ceil(p * len(latencies)) - 1))
            return round(latencies[idx], 2)

        successes = sum(int(r["success"]) for r in rows)
        tool_errs = sum(int(r["tool_errors"]) for r in rows)
        total_cost = round(sum(float(r["cost_usd"]) for r in rows), 6)
        failovers = sum(int(r["failover_used"]) for r in rows)
        cost_per_task = round(total_cost / n, 6) if n else 0.0
        tool_err_rate = round(tool_errs / max(1, n), 4) if n else 0.0

        success_rate = round(successes / n, 4) if n else 1.0
        error_rate = round(1.0 - success_rate, 4) if n else 0.0
        p50 = _pct(0.50)
        p95 = _pct(0.95)

        alerts: List[str] = []
        if p95 > p95_thresh:
            alerts.append(f"HIGH_LATENCY: p95={p95}ms exceeds SLO {p95_thresh}ms")
        if error_rate > err_thresh:
            alerts.append(f"HIGH_ERROR_RATE: error_rate={error_rate:.1%} exceeds SLO {err_thresh:.1%}")
        if tool_err_rate > tool_err_thresh:
            alerts.append(f"HIGH_TOOL_ERROR_RATE: tool_error_rate={tool_err_rate:.1%} exceeds SLO {tool_err_thresh:.1%}")
        if cost_per_task > cost_thresh:
            alerts.append(f"HIGH_COST_PER_TASK: ${cost_per_task:.6f} exceeds SLO ${cost_thresh:.4f}")
        if failovers > 0:
            alerts.append(f"PROVIDER_FAILOVER_ACTIVE: {failovers} request(s) served via backup provider")

        routing_counts: Dict[str, int] = {}
        for r in rows:
            tier_key = f"{r.get('route_tier') or 'default'}:{r.get('model') or 'unknown'}"
            routing_counts[tier_key] = routing_counts.get(tier_key, 0) + 1

        return {
            "total_requests": n,
            "success_rate": success_rate,
            "error_rate": error_rate,
            "p50_latency_ms": p50,
            "p95_latency_ms": p95,
            "cost_per_task_usd": cost_per_task,
            "total_cost_usd": total_cost,
            "tool_error_rate": tool_err_rate,
            "failovers_triggered": failovers,
            "alerts": alerts,
            "thresholds": {
                "p95_alert_ms": p95_thresh,
                "error_rate_alert": err_thresh,
                "tool_error_rate_alert": tool_err_thresh,
                "cost_per_task_alert_usd": cost_thresh,
            },
            "routing_breakdown": routing_counts,
            "online_eval_summary": self.build_online_eval_summary(),
            "shadow_summary": self.build_shadow_comparison_report(),
            "per_tenant_costs": self.build_per_tenant_cost_report(),
        }

    # -------------------------------------------------------------------------
    # User Feedback Flowing Back Into Challenge 13 Eval Dataset
    # -------------------------------------------------------------------------

    def record_feedback(
        self,
        principal: TenantPrincipal,
        session_id: str,
        prompt: str,
        response: str,
        rating: int,
        comment: str = "",
        feedback_dataset_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        from challenges.ch13_evals.dataset import append_feedback_eval_case
        from challenges.ch14_security.guardrails import redact_pii_and_secrets

        safe_prompt = redact_pii_and_secrets(prompt)
        safe_response = redact_pii_and_secrets(response)
        safe_comment = redact_pii_and_secrets(comment)
        passed = rating >= 4
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn, is_pg = self._acquire()
            try:
                if is_pg:
                    row = self._exec(
                        conn,
                        True,
                        """
                        INSERT INTO user_feedback (tenant_id, user_id, session_id, prompt, response, rating, passed, comment, ts)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING id
                        """,
                        (principal.tenant_id, principal.user_id, session_id, safe_prompt, safe_response, rating, 1 if passed else 0, safe_comment, now),
                        fetchone=True,
                    )
                    fb_id = int(row["id"])
                else:
                    cur = self._exec(
                        conn,
                        False,
                        """
                        INSERT INTO user_feedback (tenant_id, user_id, session_id, prompt, response, rating, passed, comment, ts)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (principal.tenant_id, principal.user_id, session_id, safe_prompt, safe_response, rating, 1 if passed else 0, safe_comment, now),
                    )
                    fb_id = cur.lastrowid
                conn.commit()
            finally:
                self._release(conn, is_pg)

        eval_case = {
            "task_id": f"fb_{principal.tenant_id}_{fb_id}",
            "tenant_id": principal.tenant_id,
            "rating": rating,
            "prompt": safe_prompt,
            "expected_outcome": "pass" if passed else "needs_improvement",
            "comment": safe_comment,
        }
        default_fb_path = (
            Path(os.getenv("DESK_FEEDBACK_DATASET_PATH", "")).resolve()
            if os.getenv("DESK_FEEDBACK_DATASET_PATH", "").strip()
            else (None if self.db_path == DEFAULT_PROD_DB else (self.db_path.parent / "feedback_eval_cases.jsonl"))
        )
        persisted_task = append_feedback_eval_case(eval_case, dataset_path=feedback_dataset_path or default_fb_path)
        return {
            "feedback_id": fb_id,
            "tenant_id": principal.tenant_id,
            "rating": rating,
            "added_to_eval_dataset": True,
            "eval_case": persisted_task.model_dump(),
        }
