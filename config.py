"""Application configuration loaded from environment variables and optional .env file."""
import os
import secrets

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback when python-dotenv isn't installed
    def load_dotenv(*_args, **_kwargs):
        return False

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

INSTANCE_DIR = os.environ.get("INSTANCE_DIR", os.path.join(BASE_DIR, "instance"))
DB_PATH = os.environ.get("DB_PATH", os.path.join(INSTANCE_DIR, "registry.db"))

KEYS_DIR = os.environ.get("KEYS_DIR", os.path.join(BASE_DIR, "keys"))
PRIVATE_KEY_PATH = os.path.join(KEYS_DIR, "private_key.pem")
PUBLIC_KEY_PATH = os.path.join(KEYS_DIR, "public_key.pem")

UPLOAD_DIR = os.environ.get("UPLOAD_DIR", os.path.join(BASE_DIR, "uploads"))
LOG_DIR = os.environ.get("LOG_DIR", os.path.join(BASE_DIR, "logs"))
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

APP_HOST = os.environ.get("APP_HOST", "0.0.0.0")
APP_PORT = int(os.environ.get("APP_PORT", "5000"))

INSTITUTION_NAME = os.environ.get("INSTITUTION_NAME", "NHCE Institute of Technology")
DEFAULT_ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
GENESIS_HASH = "0" * 64

_EPHEMERAL_SECRET_KEY = secrets.token_hex(32)


def get_flask_secret_key() -> tuple[str, bool]:
    """Return (secret_key, is_ephemeral). Uses FLASK_SECRET_KEY when configured."""
    val = os.environ.get("FLASK_SECRET_KEY", "").strip()
    if val:
        return val, False
    return _EPHEMERAL_SECRET_KEY, True


def get_initial_admin_password() -> str:
    """Return the initial admin password from ADMIN_PASSWORD."""
    pw = os.environ.get("ADMIN_PASSWORD", "").strip()
    if not pw:
        raise RuntimeError(
            "ADMIN_PASSWORD is not set. Copy .env.example to .env and configure ADMIN_PASSWORD."
        )
    return pw


def get_key_passphrase() -> bytes:
    """Return the RSA private key passphrase from KEY_PASSPHRASE."""
    passphrase = os.environ.get("KEY_PASSPHRASE", "").strip()
    if not passphrase:
        raise RuntimeError(
            "KEY_PASSPHRASE is not set. Copy .env.example to .env and configure KEY_PASSPHRASE."
        )
    return passphrase.encode("utf-8")
