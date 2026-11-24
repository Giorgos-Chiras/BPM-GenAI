"""Confirm corrected XES downloads work from the shared Q3–Q5 backend."""

import unittest
from fastapi.testclient import TestClient
from unified_app import app


class UnifiedDownloadTests(unittest.TestCase):
    def test_shared_server_download_route(self):
        self.assertIn("/api/q5/download/{file_id}", app.openapi()["paths"])
        response = TestClient(app).get("/api/q5/download/statistical_csv")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Corrected_Timestamp", response.content)
        self.assertEqual(TestClient(app).get("/api/q5/download/not_allowed").status_code, 404)


if __name__ == "__main__":
    unittest.main()
