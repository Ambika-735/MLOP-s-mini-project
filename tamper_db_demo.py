"""DEMO ONLY: simulates an attacker editing the SQLite database directly.

    python tamper_db_demo.py CERT-2024-002            -> changes the student name in the DB
    python tamper_db_demo.py CERT-2024-002 --restore  -> puts the original name back

After tampering, open the Admin Dashboard: the hash-chain card turns red, and
verifying that certificate returns INVALID (registry record tampered).
"""
import json
import os
import sys

import config
import database as db

BACKUP = os.path.join(config.INSTANCE_DIR, "tamper_backup.json")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cert_id = sys.argv[1]
    restore = "--restore" in sys.argv
    conn = db.get_conn()
    try:
        row = conn.execute("SELECT student_name FROM certificates WHERE cert_id=?", (cert_id,)).fetchone()
        if row is None:
            print("No such certificate:", cert_id)
            return
        if os.path.exists(BACKUP):
            with open(BACKUP, encoding="utf-8") as f:
                backups = json.load(f)
        else:
            backups = {}
        if restore:
            if cert_id not in backups:
                print("Nothing to restore for", cert_id)
                return
            conn.execute("UPDATE certificates SET student_name=? WHERE cert_id=?", (backups.pop(cert_id), cert_id))
            print("Restored original name.")
        else:
            backups.setdefault(cert_id, row["student_name"])
            conn.execute("UPDATE certificates SET student_name='Hacked Name' WHERE cert_id=?", (cert_id,))
            print("Database record modified directly (student_name -> 'Hacked Name').")
        conn.commit()
    finally:
        conn.close()
    with open(BACKUP, "w", encoding="utf-8") as f:
        json.dump(backups, f)


if __name__ == "__main__":
    main()
