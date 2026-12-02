"""SQLite user store, role management, PBKDF2 password hashing, and JWT sessions."""

import hashlib
import hmac
import re
import secrets
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

import jwt
from fastapi import Depends, Header, HTTPException, status

from app.config import settings
from app.models import VALID_ROLES, UserPublic

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt_bytes = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, 200_000)
    return f"{salt_bytes.hex()}${digest.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, digest_hex = stored_hash.split("$", 1)
        salt_bytes = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except ValueError:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, 200_000)
    return hmac.compare_digest(candidate, expected)


class AuthService:
    """Manages user registration, credential verification, roles, and JWT issuance."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or settings.DB_PATH
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'candidate',
                    created_at TEXT NOT NULL
                )
                """
            )
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(users)").fetchall()
            }
            if "role" not in cols:
                conn.execute(
                    "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'candidate'"
                )
            conn.commit()

    @staticmethod
    def _normalize_role(role: str) -> str:
        clean_role = (role or "candidate").strip().lower()
        if clean_role not in VALID_ROLES:
            raise ValueError(
                f"Invalid role '{role}'. Choose one of: {', '.join(sorted(VALID_ROLES))}."
            )
        return clean_role

    def register_user(
        self,
        full_name: str,
        email: str,
        password: str,
        role: str = "candidate",
    ) -> UserPublic:
        clean_name = full_name.strip()
        clean_email = email.strip().lower()
        clean_role = self._normalize_role(role)

        if not clean_name:
            raise ValueError("Full name is required.")
        if not _EMAIL_RE.match(clean_email):
            raise ValueError("Please enter a valid email address.")
        if len(password) < 6:
            raise ValueError("Password must be at least 6 characters long.")

        user_id = uuid.uuid4().hex[:12]
        created_at = datetime.now(timezone.utc).isoformat()
        pwd_hash = _hash_password(password)

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM users WHERE email = ?", (clean_email,)
            ).fetchone()
            if existing:
                raise ValueError("An account with this email already exists.")

            conn.execute(
                """
                INSERT INTO users (id, full_name, email, password_hash, role, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (user_id, clean_name, clean_email, pwd_hash, clean_role, created_at),
            )
            conn.commit()

        return UserPublic(
            user_id=user_id,
            full_name=clean_name,
            email=clean_email,
            role=clean_role,
            created_at=created_at,
        )

    def authenticate_user(self, email: str, password: str) -> UserPublic:
        clean_email = email.strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, full_name, email, password_hash, role, created_at FROM users WHERE email = ?",
                (clean_email,),
            ).fetchone()

        if not row or not _verify_password(password, row["password_hash"]):
            raise ValueError("Invalid email or password.")

        return UserPublic(
            user_id=row["id"],
            full_name=row["full_name"],
            email=row["email"],
            role=row["role"] or "candidate",
            created_at=row["created_at"],
        )

    def get_user_by_id(self, user_id: str) -> Optional[UserPublic]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, full_name, email, role, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        if not row:
            return None
        return UserPublic(
            user_id=row["id"],
            full_name=row["full_name"],
            email=row["email"],
            role=row["role"] or "candidate",
            created_at=row["created_at"],
        )

    def list_users(self) -> List[UserPublic]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, full_name, email, role, created_at FROM users ORDER BY created_at DESC"
            ).fetchall()
        return [
            UserPublic(
                user_id=r["id"],
                full_name=r["full_name"],
                email=r["email"],
                role=r["role"] or "candidate",
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def update_user_role(self, user_id: str, new_role: str) -> UserPublic:
        clean_role = self._normalize_role(new_role)
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE users SET role = ? WHERE id = ?",
                (clean_role, user_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                raise ValueError("User not found.")
        user = self.get_user_by_id(user_id)
        if not user:
            raise ValueError("User not found.")
        return user

    def delete_user(self, user_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
            conn.commit()
            return cur.rowcount > 0

    def create_access_token(self, user: UserPublic) -> str:
        now = datetime.now(timezone.utc)
        payload = {
            "sub": user.user_id,
            "email": user.email,
            "name": user.full_name,
            "role": user.role,
            "iat": now,
            "exp": now + timedelta(hours=settings.JWT_EXPIRE_HOURS),
        }
        return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)

    def decode_token(self, token: str) -> UserPublic:
        try:
            payload = jwt.decode(
                token,
                settings.JWT_SECRET_KEY,
                algorithms=[settings.JWT_ALGORITHM],
            )
        except jwt.ExpiredSignatureError as exc:
            raise ValueError("Session expired. Please sign in again.") from exc
        except jwt.InvalidTokenError as exc:
            raise ValueError("Invalid authentication token.") from exc

        user_id = payload.get("sub")
        if not user_id:
            raise ValueError("Invalid token subject.")
        user = self.get_user_by_id(str(user_id))
        if not user:
            raise ValueError("User account no longer exists.")
        return user


auth_service = AuthService()


def get_current_user(authorization: Optional[str] = Header(default=None)) -> UserPublic:
    """FastAPI dependency that extracts and validates the Bearer JWT token."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in.",
        )
    token = authorization.split(" ", 1)[1].strip()
    try:
        return auth_service.decode_token(token)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc


def require_roles(*allowed_roles: str):
    """FastAPI dependency enforcing that the authenticated user holds one of allowed_roles."""
    allowed = {r.lower() for r in allowed_roles}

    def _checker(current_user: UserPublic = Depends(get_current_user)) -> UserPublic:
        if current_user.role.lower() not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access restricted to {', '.join(sorted(allowed))} accounts.",
            )
        return current_user

    return _checker
