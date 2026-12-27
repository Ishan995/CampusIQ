"""Unit tests for the frontend homepage, static assets, and fixed PDF route."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app


class TestFrontendAndPDFRoute(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_homepage_serves_campusiq_html(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/html", resp.headers.get("content-type", ""))
        self.assertIn("CampusIQ", resp.text)
        self.assertIn("Private On-Device Academic Intelligence", resp.text)
        self.assertIn("/static/styles.css", resp.text)
        self.assertIn("/static/app.js", resp.text)

    def test_static_assets_served_locally(self) -> None:
        css_resp = self.client.get("/static/styles.css")
        self.assertEqual(css_resp.status_code, 200)
        self.assertIn("text/css", css_resp.headers.get("content-type", ""))

        js_resp = self.client.get("/static/app.js")
        self.assertEqual(js_resp.status_code, 200)
        self.assertIn("javascript", js_resp.headers.get("content-type", ""))

    def test_fixed_pdf_route_serves_curriculum_and_handles_missing(self) -> None:
        pdf_resp = self.client.get("/document/pdf")
        self.assertEqual(pdf_resp.status_code, 200)
        self.assertEqual(pdf_resp.headers.get("content-type"), "application/pdf")
        self.assertIn("inline", pdf_resp.headers.get("content-disposition", ""))
        self.assertTrue(pdf_resp.content.startswith(b"%PDF"))

        with tempfile.TemporaryDirectory() as tmpdir:
            missing_pdf = Path(tmpdir) / "missing.pdf"
            with patch("app.main.settings", Settings(pdf_path=missing_pdf)):
                missing_resp = self.client.get("/document/pdf")
                self.assertEqual(missing_resp.status_code, 404)


if __name__ == "__main__":
    unittest.main()
