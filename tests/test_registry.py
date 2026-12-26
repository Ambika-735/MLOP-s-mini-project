"""Unit tests for certificate registry, hash chaining, and verification outcomes."""
import io
import unittest

from werkzeug.datastructures import FileStorage

import crypto_utils as cu
import database as db
import registry
from tests.test_helpers import TempRuntime, make_minimal_pdf


class TestRegistry(unittest.TestCase):
    def setUp(self):
        self.ctx = TempRuntime()
        self.ctx.__enter__()
        db.init_db()
        cu.generate_keys_if_missing()

    def tearDown(self):
        self.ctx.__exit__(None, None, None)

    def test_validate_pdf_rejects_non_pdf_and_accepts_minimal_pdf(self):
        bad = FileStorage(stream=io.BytesIO(b"hello"), filename="notes.txt")
        with self.assertRaises(registry.RegistryError):
            registry.validate_pdf(bad)

        fake_pdf = FileStorage(stream=io.BytesIO(b"not a real pdf"), filename="fake.pdf")
        with self.assertRaises(registry.RegistryError):
            registry.validate_pdf(fake_pdf)

        good_bytes = make_minimal_pdf(b"valid")
        good = FileStorage(stream=io.BytesIO(good_bytes), filename="cert.pdf")
        self.assertEqual(registry.validate_pdf(good), good_bytes)

    def test_register_verify_revoke_and_tampered_outcomes(self):
        pdf1 = make_minimal_pdf(b"cert-1")
        pdf2 = make_minimal_pdf(b"cert-2")

        registry.register_certificate("CERT-2024-001", "Ananya Rao", "B.E. AIML", 2024, pdf1)
        registry.register_certificate("CERT-2024-002", "Rohit Kumar", "B.E. CSE", 2024, pdf2)

        with self.assertRaises(registry.RegistryError):
            registry.register_certificate("CERT-2024-001", "Ananya Rao", "B.E. AIML", 2024, make_minimal_pdf(b"other"))

        with self.assertRaises(registry.RegistryError):
            registry.register_certificate("CERT-2024-003", "Duplicate Doc", "B.E. CSE", 2024, pdf1)

        self.assertEqual(registry.verify_certificate("CERT-2024-001", pdf1)["result"], "AUTHENTIC")
        self.assertEqual(
            registry.verify_certificate("CERT-2024-001", make_minimal_pdf(b"edited"))["result"],
            "TAMPERED",
        )
        self.assertEqual(registry.verify_certificate("UNKNOWN-999", pdf1)["result"], "INVALID")

        registry.revoke_certificate("CERT-2024-002", "Issued in error")
        self.assertEqual(registry.verify_certificate("CERT-2024-002", pdf2)["result"], "REVOKED")
        self.assertTrue(registry.check_chain()["valid"])

        stats = registry.get_stats()
        self.assertEqual(stats["registered"], 2)
        self.assertEqual(stats["revoked"], 1)
        self.assertEqual(stats["total_checks"], 4)

    def test_direct_database_edit_breaks_hash_chain(self):
        pdf1 = make_minimal_pdf(b"chain-1")
        registry.register_certificate("CERT-2024-010", "Sneha Patil", "B.E. ISE", 2023, pdf1)

        conn = db.get_conn()
        try:
            conn.execute("UPDATE certificates SET student_name='Tampered' WHERE cert_id='CERT-2024-010'")
            conn.commit()
        finally:
            conn.close()

        chain = registry.check_chain()
        self.assertFalse(chain["valid"])
        self.assertIn("CERT-2024-010", chain["affected"])
        self.assertEqual(registry.verify_certificate("CERT-2024-010", pdf1)["result"], "INVALID")


if __name__ == "__main__":
    unittest.main()
