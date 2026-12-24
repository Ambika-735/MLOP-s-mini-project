"""SQLite helpers, schema creation, and safe column migrations."""
import os
import sqlite3

from werkzeug.security import generate_password_hash

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS admins (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS certificates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cert_id TEXT UNIQUE NOT NULL,
    student_name TEXT NOT NULL,
    course TEXT NOT NULL,
    passing_year INTEGER NOT NULL,
    file_name TEXT NOT NULL,
    doc_hash TEXT UNIQUE NOT NULL,      -- SHA-256 of the PDF
    signature TEXT NOT NULL,            -- RSA-PSS signature (base64)
    prev_hash TEXT NOT NULL,            -- record_hash of the previous row
    record_hash TEXT NOT NULL,          -- hash-chain value of this row
    issued_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',   -- ACTIVE or REVOKED
    revoked_at TEXT,
    revoke_reason TEXT
);

CREATE TABLE IF NOT EXISTS verification_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cert_id TEXT NOT NULL,
    result TEXT NOT NULL,
    checked_at TEXT NOT NULL,
    ip_address TEXT,
    cnn_label TEXT,
    cnn_tamper_prob REAL,
    cnn_latency_ms REAL,
    cnn_model_version TEXT,
    total_latency_ms REAL
);
"""

MIGRATION_COLUMNS = [
    ("cnn_label", "TEXT"),
    ("cnn_tamper_prob", "REAL"),
    ("cnn_latency_ms", "REAL"),
    ("cnn_model_version", "TEXT"),
    ("total_latency_ms", "REAL"),
]


def get_conn():
    os.makedirs(config.INSTANCE_DIR, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_verification_log_columns(conn):
    existing = {
        row["name"] for row in conn.execute("PRAGMA table_info(verification_log)").fetchall()
    }
    for col_name, col_type in MIGRATION_COLUMNS:
        if col_name not in existing:
            conn.execute(f"ALTER TABLE verification_log ADD COLUMN {col_name} {col_type}")


def init_db():
    conn = get_conn()
    try:
        conn.executescript(SCHEMA)
        _ensure_verification_log_columns(conn)
        if conn.execute("SELECT COUNT(*) FROM admins").fetchone()[0] == 0:
            conn.execute(
                "INSERT INTO admins (username, password_hash) VALUES (?, ?)",
                (
                    config.DEFAULT_ADMIN_USERNAME,
                    generate_password_hash(config.get_initial_admin_password()),
                ),
            )
        conn.commit()
    finally:
        conn.close()
