"""Check the shared FastAPI server without calling either LLM."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from unified_app import app


class UnifiedAppTests(unittest.TestCase):
    def test_both_chat_routes_exist(self):
        paths = app.openapi()["paths"]
        self.assertIn("/api/chat", paths)
        self.assertIn("/api/q5/chat", paths)

    def test_q5_uses_the_existing_python_tools(self):
        result = {
            "reply": "15 timestamp errors",
            "provider": "openai",
            "model": "gpt-6-luna",
            "tools": [],
            "input_tokens": 10,
            "output_tokens": 5,
            "seconds": 0.1,
            "model_seconds": 0.1,
            "estimated_cost_usd": 0.00001,
        }
        with patch("q5_app.ask", return_value=result), patch("q5_app.save_usage"):
            response = TestClient(app).post(
                "/api/q5/chat",
                json={
                    "provider": "openai",
                    "messages": [{"role": "user", "content": "Count timestamp errors"}],
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["reply"], "15 timestamp errors")


if __name__ == "__main__":
    unittest.main()
