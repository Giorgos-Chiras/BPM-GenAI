
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from q5_app import ChatRequest, app, q5_chat


class Q5AppTests(unittest.TestCase):

    def test_page_and_routes_exist(self):
        client = TestClient(app)

        response = client.get("/q5")
        self.assertEqual(response.status_code, 200)

        self.assertIn("/api/q5/chat", app.openapi()["paths"])

    def test_chat_with_mocked_model(self):
        answer = {
            "reply": "15 errors",
            "provider": "claude",
            "model": "claude-haiku-5-5",
            "tools": [],
            "input_tokens": 50,
            "output_tokens": 10,
            "seconds": 1.0,
            "model_seconds": 0.9,
            "estimated_cost_usd": 0.00001,
        }

        request = ChatRequest(
            provider="claude",
            messages=[{"role": "user", "content": "Count errors"}],
        )

        with patch("q5_app.ask", return_value=answer), \
             patch("q5_app.save_usage"):
            result = q5_chat(request)

        self.assertEqual(result["reply"], "15 errors")

    def test_reject_unsupported_provider(self):
        with self.assertRaises(ValidationError):
            ChatRequest(
                provider="unsupported",
                messages=[{"role": "user", "content": "Count"}],
            )

    def test_missing_key_has_helpful_error(self):
        request = ChatRequest(
            provider="claude",
            messages=[{"role": "user", "content": "Count"}],
        )

        with patch(
            "q5_app.ask",
            side_effect=RuntimeError(
                "Missing ANTHROPIC_API_KEY in the project root .env file."
            ),
        ):
            with self.assertRaises(HTTPException) as context:
                q5_chat(request)

        self.assertEqual(context.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
