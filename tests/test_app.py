"""Integration tests for Flask routes, CSRF protection, auth guards, and /health."""
import io
import re
import unittest

from tests.test_helpers import TempRuntime, make_minimal_pdf
import app as app_module

CSRF_RE = re.compile(r'name="_csrf"\s+value="([^"]+)"')


def _extract_csrf(html: str) -> str:
    match = CSRF_RE.search(html)
    if not match:
        raise AssertionError("CSRF token not found in HTML response")
    return match.group(1)


class TestFlaskApp(unittest.TestCase):
    def setUp(self):
        self.ctx = TempRuntime()
        self.ctx.__enter__()
        self.flask_app = app_module.create_app(init_runtime=True)
        self.flask_app.config["TESTING"] = True
        self.client = self.flask_app.test_client()

    def tearDown(self):
        for handler in list(self.flask_app.logger.handlers):
            if hasattr(handler, "baseFilename"):
                handler.close()
                self.flask_app.logger.removeHandler(handler)
        self.ctx.__exit__(None, None, None)

    def _login(self, username: str = "admin", password: str = "TestAdmin#123"):
        page = self.client.get("/login")
        csrf = _extract_csrf(page.get_data(as_text=True))
        return self.client.post(
            "/login",
            data={"_csrf": csrf, "username": username, "password": password},
            follow_redirects=True,
        )

    def test_public_routes_and_security_headers(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(res.headers.get("X-Frame-Options"), "DENY")

        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        data = health.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["database"], "ok")
        self.assertTrue(data["public_key_present"])

        pk = self.client.get("/public-key")
        self.assertEqual(pk.status_code, 200)
        self.assertIn(b"BEGIN PUBLIC KEY", pk.data)
        pk.close()

    def test_admin_routes_require_login(self):
        for route in ("/dashboard", "/register", "/certificates"):
            res = self.client.get(route)
            self.assertEqual(res.status_code, 302)
            self.assertIn("/login", res.headers["Location"])

    def test_csrf_protection_rejects_missing_token(self):
        res = self.client.post("/login", data={"username": "admin", "password": "TestAdmin#123"})
        self.assertEqual(res.status_code, 400)

    def test_end_to_end_register_verify_download_revoke_flow(self):
        bad_login = self._login(password="wrong-password")
        self.assertEqual(bad_login.status_code, 401)

        login_res = self._login()
        self.assertEqual(login_res.status_code, 200)
        self.assertIn(b"Admin Dashboard", login_res.data)

        pdf = make_minimal_pdf(b"flask-e2e")
        reg_page = self.client.get("/register")
        reg_csrf = _extract_csrf(reg_page.get_data(as_text=True))
        reg_res = self.client.post(
            "/register",
            data={
                "_csrf": reg_csrf,
                "cert_id": "CERT-2025-101",
                "student_name": "Priya Nair",
                "course": "B.E. Artificial Intelligence and Machine Learning",
                "passing_year": "2025",
                "document": (io.BytesIO(pdf), "cert.pdf"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(reg_res.status_code, 200)
        self.assertIn(b"Registered: CERT-2025-101", reg_res.data)

        ver_page = self.client.get("/verify")
        ver_csrf = _extract_csrf(ver_page.get_data(as_text=True))
        ver_res = self.client.post(
            "/verify",
            data={
                "_csrf": ver_csrf,
                "cert_id": "CERT-2025-101",
                "document": (io.BytesIO(pdf), "cert.pdf"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(ver_res.status_code, 200)
        self.assertIn(b"AUTHENTIC", ver_res.data)

        dl = self.client.get("/certificates/CERT-2025-101/download")
        self.assertEqual(dl.status_code, 200)
        self.assertEqual(dl.data, pdf)
        dl.close()

        certs_page = self.client.get("/certificates?q=Priya")
        self.assertEqual(certs_page.status_code, 200)
        self.assertIn(b"CERT-2025-101", certs_page.data)

        revoke_csrf = _extract_csrf(certs_page.get_data(as_text=True))
        revoke_res = self.client.post(
            "/admin/revoke/CERT-2025-101",
            data={"_csrf": revoke_csrf, "reason": "Test revocation"},
            follow_redirects=True,
        )
        self.assertEqual(revoke_res.status_code, 200)
        self.assertIn(b"REVOKED", revoke_res.data)

        logout_csrf = _extract_csrf(revoke_res.get_data(as_text=True))
        logout_res = self.client.post("/logout", data={"_csrf": logout_csrf}, follow_redirects=True)
        self.assertEqual(logout_res.status_code, 200)


if __name__ == "__main__":
    unittest.main()
