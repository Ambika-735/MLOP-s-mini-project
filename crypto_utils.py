"""Cryptographic helpers: SHA-256 hashing, RSA-PSS signing/verification, and hash-chain values."""
import base64
import hashlib
import json
import os

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

import config


def sha256_hex(data: bytes) -> str:
    """Return lowercase SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def signing_message(cert_id: str, student_name: str, course: str, passing_year: int, doc_hash: str) -> bytes:
    """Build a canonical UTF-8 payload for RSA-PSS signing and verification."""
    payload = {
        "cert_id": cert_id,
        "student_name": student_name,
        "course": course,
        "passing_year": int(passing_year),
        "doc_hash": doc_hash,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_record_hash(
    prev_hash: str,
    cert_id: str,
    student_name: str,
    course: str,
    passing_year: int,
    doc_hash: str,
    signature: str,
    issued_at: str,
) -> str:
    """Compute the SHA-256 hash-chain digest for a certificate registry record."""
    payload = {
        "prev_hash": prev_hash,
        "cert_id": cert_id,
        "student_name": student_name,
        "course": course,
        "passing_year": int(passing_year),
        "doc_hash": doc_hash,
        "signature": signature,
        "issued_at": issued_at,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_hex(raw)


def generate_keys_if_missing() -> bool:
    """Create a passphrase-protected 2048-bit RSA keypair if either PEM file is absent.

    Returns True if a new keypair was generated, False if existing keys were kept.
    """
    if os.path.isfile(config.PRIVATE_KEY_PATH) and os.path.isfile(config.PUBLIC_KEY_PATH):
        return False

    os.makedirs(config.KEYS_DIR, exist_ok=True)
    passphrase = config.get_key_passphrase()

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.BestAvailableEncryption(passphrase),
    )
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    with open(config.PRIVATE_KEY_PATH, "wb") as f:
        f.write(private_pem)
    try:
        os.chmod(config.PRIVATE_KEY_PATH, 0o600)
    except OSError:
        pass

    with open(config.PUBLIC_KEY_PATH, "wb") as f:
        f.write(public_pem)
    return True


def _load_private_key():
    with open(config.PRIVATE_KEY_PATH, "rb") as f:
        return serialization.load_pem_private_key(f.read(), password=config.get_key_passphrase())


def _load_public_key():
    with open(config.PUBLIC_KEY_PATH, "rb") as f:
        return serialization.load_pem_public_key(f.read())


def sign(message: bytes) -> str:
    """Sign message bytes with the institution's RSA private key (PSS + SHA-256) and return base64."""
    private_key = _load_private_key()
    sig = private_key.sign(
        message,
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH),
        hashes.SHA256(),
    )
    return base64.b64encode(sig).decode("ascii")


def verify(message: bytes, signature_b64: str) -> bool:
    """Verify a base64 RSA-PSS signature using the institution's public key."""
    if not signature_b64:
        return False
    try:
        sig = base64.b64decode(signature_b64, validate=True)
        public_key = _load_public_key()
        public_key.verify(
            sig,
            message,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.MAX_LENGTH),
            hashes.SHA256(),
        )
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False
