"""Application configuration loaded from environment variables."""

import os
import secrets
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _load_or_create_jwt_secret(data_dir: Path) -> str:
    env_secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if len(env_secret) >= 32:
        return env_secret
    secret_file = data_dir / ".jwt_secret"
    if secret_file.exists():
        stored = secret_file.read_text(encoding="utf-8").strip()
        if len(stored) >= 32:
            return stored
    data_dir.mkdir(parents=True, exist_ok=True)
    generated = secrets.token_hex(32)
    secret_file.write_text(generated, encoding="utf-8")
    return generated


class Settings:
    """Centralized configuration for the Resume & Job Matcher service."""

    APP_TITLE: str = "Resume & Job Description Matcher"
    APP_VERSION: str = "1.1.0"

    DATA_DIR: Path = BASE_DIR / "data"
    UPLOAD_DIR: Path = DATA_DIR / "uploads"
    INDEX_DIR: Path = DATA_DIR / "faiss_index"
    DB_PATH: Path = DATA_DIR / "users.db"

    JWT_SECRET_KEY: str = _load_or_create_jwt_secret(DATA_DIR)
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_HOURS: int = int(os.getenv("JWT_EXPIRE_HOURS", "24"))

    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    GEMINI_CHAT_MODEL: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")
    GEMINI_EMBED_MODEL: str = os.getenv("GEMINI_EMBED_MODEL", "models/text-embedding-004")

    CHUNK_MAX_CHARS: int = int(os.getenv("CHUNK_MAX_CHARS", "650"))
    CHUNK_OVERLAP_CHARS: int = int(os.getenv("CHUNK_OVERLAP_CHARS", "80"))
    LOCAL_EMBED_DIM: int = 384


settings = Settings()
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
settings.INDEX_DIR.mkdir(parents=True, exist_ok=True)
