"""Shared helpers for SecureDocVerify tests."""
import os
import tempfile

# Ensure importing app.py does not create runtime files in the repository root.
os.environ.setdefault("SKIP_APP_INIT", "1")


def make_minimal_pdf(marker: bytes = b"original") -> bytes:
    """Return minimal syntactically valid PDF bytes accepted by registry.validate_pdf."""
    return (
        b"%PDF-1.4\n"
        b"1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n"
        b"2 0 obj<< /Type /Pages /Kids [] /Count 0 >>endobj\n"
        b"% " + marker + b"\n"
        b"%%EOF\n"
    )


class TempRuntime:
    """Context manager redirecting config paths and env vars to an isolated temp directory."""

    def __init__(self, admin_password: str = "TestAdmin#123", key_passphrase: str = "TestKey#123"):
        self.admin_password = admin_password
        self.key_passphrase = key_passphrase
        self._tmpdir = None
        self._saved_attrs = {}
        self._saved_env = {}

    def __enter__(self):
        import config

        self._tmpdir = tempfile.TemporaryDirectory()
        root = self._tmpdir.name

        for key in ("ADMIN_PASSWORD", "KEY_PASSPHRASE", "FLASK_SECRET_KEY", "CNN_ENABLED"):
            self._saved_env[key] = os.environ.get(key)

        os.environ["ADMIN_PASSWORD"] = self.admin_password
        os.environ["KEY_PASSPHRASE"] = self.key_passphrase
        os.environ["FLASK_SECRET_KEY"] = "test-secret-key-for-unit-tests"
        os.environ["CNN_ENABLED"] = "false"

        updates = {
            "INSTANCE_DIR": os.path.join(root, "instance"),
            "DB_PATH": os.path.join(root, "instance", "registry.db"),
            "KEYS_DIR": os.path.join(root, "keys"),
            "PRIVATE_KEY_PATH": os.path.join(root, "keys", "private_key.pem"),
            "PUBLIC_KEY_PATH": os.path.join(root, "keys", "public_key.pem"),
            "UPLOAD_DIR": os.path.join(root, "uploads"),
            "LOG_DIR": os.path.join(root, "logs"),
        }
        for name, val in updates.items():
            self._saved_attrs[name] = getattr(config, name)
            setattr(config, name, val)

        return root

    def __exit__(self, *_exc):
        import config

        for name, val in self._saved_attrs.items():
            setattr(config, name, val)
        for key, val in self._saved_env.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
