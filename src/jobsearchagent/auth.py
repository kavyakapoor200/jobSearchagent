"""Authentication, signed HttpOnly session cookies, and workspace isolation for JobSearchAgent.

Supports:
- Registered accounts stored in SQLite (`auth.db` on EBS) with persistent per-user
  `profile.json` and `jobs.csv` directories.
- Ephemeral Guest trials stored under temporary storage (`/tmp`) allowing 1 complete
  demo run (including resume upload + 1 query + any HITL Approve/Reject steps).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

SESSION_COOKIE_NAME = "jsa_session"
GUEST_MAX_DEMO_RUNS = 1
USER_COOKIE_MAX_AGE = 60 * 60 * 24 * 14  # 14 days
GUEST_COOKIE_MAX_AGE = 60 * 60 * 12  # 12 hours

_EMAIL_VALID_RE = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(val: str) -> bytes:
    padding = "=" * (-len(val) % 4)
    return base64.urlsafe_b64decode(val + padding)


def hash_password(password: str) -> str:
    """Hash a password using scrypt with a random 16-byte salt."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored scrypt hash in constant time."""
    try:
        scheme, salt_hex, digest_hex = stored_hash.split("$", 2)
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=16384,
            r=8,
            p=1,
            dklen=32,
        )
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


@dataclass(frozen=True)
class WorkspaceContext:
    """Resolved authenticated user or guest workspace paths and limits."""

    mode: str  # "user" | "guest" | "local"
    subject_id: str
    workspace_key: str
    display_name: str
    email: Optional[str]
    profile_path: Path
    csv_path: Path
    is_persistent: bool
    runs_used: int = 0
    runs_limit: Optional[int] = None
    active_thread_id: Optional[str] = None


class AuthStore:
    """SQLite-backed user accounts, guest trial tracking, and HMAC-signed session tokens."""

    def __init__(
        self,
        *,
        db_path: Path | str,
        state_root: Path | str,
        guest_root: Optional[Path | str] = None,
        secret_key: Optional[str] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.state_root = Path(state_root)
        self.guest_root = (
            Path(guest_root)
            if guest_root is not None
            else Path(tempfile.gettempdir()) / "jobsearchagent_guests"
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_root.mkdir(parents=True, exist_ok=True)
        self.guest_root.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._secret_bytes = self._resolve_secret(secret_key)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS guest_trials (
                    guest_id TEXT PRIMARY KEY,
                    runs_used INTEGER NOT NULL DEFAULT 0,
                    active_thread_id TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS app_secrets (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )

    def _resolve_secret(self, explicit_secret: Optional[str]) -> bytes:
        env_secret = (explicit_secret or os.getenv("AUTH_SECRET_KEY", "")).strip()
        if env_secret:
            return hashlib.sha256(env_secret.encode("utf-8")).digest()

        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM app_secrets WHERE key = 'cookie_hmac_secret'"
            ).fetchone()
            if row is not None:
                return bytes.fromhex(row["value"])

            generated = secrets.token_bytes(32)
            conn.execute(
                "INSERT INTO app_secrets (key, value) VALUES ('cookie_hmac_secret', ?)",
                (generated.hex(),),
            )
            return generated

    def issue_token(self, *, mode: str, subject_id: str, max_age_seconds: int) -> str:
        """Create a tamper-proof HMAC-SHA256 signed session cookie value."""
        payload = {
            "mode": mode,
            "id": subject_id,
            "exp": int(time.time()) + max_age_seconds,
        }
        encoded = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        sig = hmac.new(self._secret_bytes, encoded.encode("ascii"), hashlib.sha256).digest()
        return f"{encoded}.{_b64url_encode(sig)}"

    def verify_token(self, token: str) -> Optional[Dict[str, Any]]:
        """Validate signature and expiration of a session cookie value."""
        if not token or "." not in token:
            return None
        try:
            encoded, sig_b64 = token.split(".", 1)
            expected_sig = hmac.new(
                self._secret_bytes, encoded.encode("ascii"), hashlib.sha256
            ).digest()
            actual_sig = _b64url_decode(sig_b64)
            if not hmac.compare_digest(expected_sig, actual_sig):
                return None
            payload = json.loads(_b64url_decode(encoded).decode("utf-8"))
            if int(payload.get("exp", 0)) < int(time.time()):
                return None
            if payload.get("mode") not in ("user", "guest") or not payload.get("id"):
                return None
            return payload
        except Exception:
            return None

    def register_user(self, *, email: str, name: str, password: str) -> Dict[str, Any]:
        """Create a new persistent user account or raise ValueError on invalid/duplicate input."""
        clean_email = (email or "").strip().lower()
        clean_name = (name or "").strip() or clean_email.split("@")[0]
        if not _EMAIL_VALID_RE.match(clean_email):
            raise ValueError("Please enter a valid email address.")
        if len(password or "") < 6:
            raise ValueError("Password must be at least 6 characters long.")

        user_id = f"usr-{secrets.token_hex(8)}"
        pw_hash = hash_password(password)
        now = time.time()
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO users (id, email, name, password_hash, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (user_id, clean_email, clean_name[:80], pw_hash, now),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError("An account with this email already exists.") from exc

        (self.state_root / "users" / user_id).mkdir(parents=True, exist_ok=True)
        return {"id": user_id, "email": clean_email, "name": clean_name[:80]}

    def authenticate_user(self, *, email: str, password: str) -> Optional[Dict[str, Any]]:
        """Verify user credentials and return public user info or None."""
        clean_email = (email or "").strip().lower()
        if not clean_email or not password:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, email, name, password_hash FROM users WHERE email = ?",
                (clean_email,),
            ).fetchone()
        if row is None or not verify_password(password, row["password_hash"]):
            return None
        (self.state_root / "users" / row["id"]).mkdir(parents=True, exist_ok=True)
        return {"id": row["id"], "email": row["email"], "name": row["name"]}

    def create_guest_trial(self) -> Dict[str, Any]:
        """Register a fresh ephemeral guest trial with 1 demo run allowance."""
        self.cleanup_stale_guests()
        guest_id = f"gst-{secrets.token_hex(8)}"
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO guest_trials (guest_id, runs_used, active_thread_id, created_at, updated_at)
                VALUES (?, 0, NULL, ?, ?)
                """,
                (guest_id, now, now),
            )
        (self.guest_root / guest_id).mkdir(parents=True, exist_ok=True)
        return {
            "id": guest_id,
            "runs_used": 0,
            "runs_limit": GUEST_MAX_DEMO_RUNS,
            "has_active_hitl": False,
        }

    def resolve_workspace(self, token: Optional[str]) -> Optional[WorkspaceContext]:
        """Resolve a verified cookie token into an isolated user or guest workspace."""
        payload = self.verify_token(token or "")
        if payload is None:
            return None

        mode = payload["mode"]
        subject_id = str(payload["id"])

        if mode == "user":
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT id, email, name FROM users WHERE id = ?",
                    (subject_id,),
                ).fetchone()
            if row is None:
                return None
            user_dir = self.state_root / "users" / subject_id
            user_dir.mkdir(parents=True, exist_ok=True)
            return WorkspaceContext(
                mode="user",
                subject_id=subject_id,
                workspace_key=f"user:{subject_id}",
                display_name=row["name"],
                email=row["email"],
                profile_path=user_dir / "profile.json",
                csv_path=user_dir / "jobs.csv",
                is_persistent=True,
                runs_used=0,
                runs_limit=None,
                active_thread_id=None,
            )

        with self._connect() as conn:
            row = conn.execute(
                "SELECT guest_id, runs_used, active_thread_id FROM guest_trials WHERE guest_id = ?",
                (subject_id,),
            ).fetchone()
        if row is None:
            return None
        guest_dir = self.guest_root / subject_id
        guest_dir.mkdir(parents=True, exist_ok=True)
        return WorkspaceContext(
            mode="guest",
            subject_id=subject_id,
            workspace_key=f"guest:{subject_id}",
            display_name="Guest Demo",
            email=None,
            profile_path=guest_dir / "profile.json",
            csv_path=guest_dir / "jobs.csv",
            is_persistent=False,
            runs_used=int(row["runs_used"]),
            runs_limit=GUEST_MAX_DEMO_RUNS,
            active_thread_id=row["active_thread_id"],
        )

    def try_consume_guest_run(self, guest_id: str) -> bool:
        """Atomically consume the single guest demo run. Returns False if already exhausted."""
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE guest_trials
                SET runs_used = runs_used + 1, updated_at = ?
                WHERE guest_id = ? AND runs_used < ?
                """,
                (now, guest_id, GUEST_MAX_DEMO_RUNS),
            )
            return cur.rowcount == 1

    def rollback_guest_run(self, guest_id: str) -> None:
        """Restore the guest run slot if execution failed with an unexpected error before returning."""
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE guest_trials
                SET runs_used = MAX(0, runs_used - 1), updated_at = ?
                WHERE guest_id = ?
                """,
                (now, guest_id),
            )

    def set_guest_active_thread(self, guest_id: str, thread_id: Optional[str]) -> None:
        """Track paused HITL thread so a guest can Approve or Reject to finish their demo run."""
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE guest_trials
                SET active_thread_id = ?, updated_at = ?
                WHERE guest_id = ?
                """,
                (thread_id, now, guest_id),
            )

    def can_guest_resume_thread(self, guest_id: str, thread_id: str) -> bool:
        """Return True if the guest is resuming the paused HITL thread from their active demo run."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT active_thread_id FROM guest_trials WHERE guest_id = ?",
                (guest_id,),
            ).fetchone()
        return bool(row is not None and row["active_thread_id"] == thread_id)

    def cleanup_stale_guests(self, max_age_seconds: int = 86400) -> int:
        """Purge expired guest workspaces from /tmp and SQLite."""
        cutoff = time.time() - max_age_seconds
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT guest_id FROM guest_trials WHERE updated_at < ?",
                (cutoff,),
            ).fetchall()
            if not rows:
                return 0
            guest_ids = [r["guest_id"] for r in rows]
            conn.executemany(
                "DELETE FROM guest_trials WHERE guest_id = ?",
                [(gid,) for gid in guest_ids],
            )
        removed = 0
        for gid in guest_ids:
            gdir = self.guest_root / gid
            if gdir.exists():
                shutil.rmtree(gdir, ignore_errors=True)
            removed += 1
        return removed
