"""Unit tests for cryptographic utilities."""
import os
import unittest

import config
import crypto_utils as cu
from tests.test_helpers import TempRuntime


class TestCryptoUtils(unittest.TestCase):
    def test_sha256_hex_is_deterministic_and_64_chars(self):
        h1 = cu.sha256_hex(b"hello world")
        h2 = cu.sha256_hex(b"hello world")
        h3 = cu.sha256_hex(b"hello world!")
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)
        self.assertEqual(len(h1), 64)

    def test_signing_message_and_record_hash_change_on_edit(self):
        doc_hash = cu.sha256_hex(b"doc")
        m1 = cu.signing_message("CERT-001", "Ananya Rao", "AIML", 2024, doc_hash)
        m2 = cu.signing_message("CERT-001", "Ananya Rao", "AIML", 2025, doc_hash)
        self.assertNotEqual(m1, m2)

        r1 = cu.compute_record_hash(config.GENESIS_HASH, "CERT-001", "Ananya Rao", "AIML", 2024, doc_hash, "sig", "ts")
        r2 = cu.compute_record_hash(config.GENESIS_HASH, "CERT-001", "Evil Name", "AIML", 2024, doc_hash, "sig", "ts")
        self.assertNotEqual(r1, r2)

    def test_key_generation_and_rsa_pss_sign_verify(self):
        with TempRuntime():
            self.assertTrue(cu.generate_keys_if_missing())
            self.assertTrue(os.path.isfile(config.PRIVATE_KEY_PATH))
            self.assertTrue(os.path.isfile(config.PUBLIC_KEY_PATH))
            self.assertFalse(cu.generate_keys_if_missing())

            msg = cu.signing_message("CERT-001", "Ananya Rao", "AIML", 2024, cu.sha256_hex(b"pdf"))
            sig = cu.sign(msg)
            self.assertTrue(cu.verify(msg, sig))
            self.assertFalse(cu.verify(msg + b"x", sig))
            self.assertFalse(cu.verify(msg, "not-valid-base64!!!"))
            self.assertFalse(cu.verify(msg, ""))


if __name__ == "__main__":
    unittest.main()
