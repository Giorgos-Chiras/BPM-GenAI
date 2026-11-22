import asyncio
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx2 as httpx
from openai import APIConnectionError, APIStatusError

from digital_assistant import app


async def post_chat(payload):
    """Exercise validation and routing through ASGI without an HTTP test client."""
    events = []

    async def receive():
        return {
            "type": "http.request",
            "body": json.dumps(payload).encode(),
            "more_body": False,
        }

    async def send(event):
        events.append(event)

    await app(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/chat",
            "raw_path": b"/api/chat",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        },
        receive,
        send,
    )
    status = next(event["status"] for event in events if event["type"] == "http.response.start")
    body = b"".join(event.get("body", b"") for event in events if event["type"] == "http.response.body")
    return status, json.loads(body)


class ChatAPITests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {"API_KEY": "test-key"}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        client_patch = patch("digital_assistant.OpenAI")
        self.client_factory = client_patch.start()
        self.addCleanup(client_patch.stop)
        self.csv_content = b"CaseID,Cost\nCase_1,264\n"
        csv_patch = patch("digital_assistant.Path.read_bytes", return_value=self.csv_content)
        self.read_csv = csv_patch.start()
        self.addCleanup(csv_patch.stop)
        client = self.client_factory.return_value.__enter__.return_value
        self.upload = client.files.create
        self.upload.return_value = SimpleNamespace(id="file-test")
        self.generate = client.responses.create
        self.generate.return_value = SimpleNamespace(output_text="An AI answer")
        self.upstream_request = httpx.Request("POST", "https://api.openai.com/v1/responses")

    def request(self, messages):
        return asyncio.run(post_chat({"messages": messages}))

    def test_reply_sends_only_latest_message_and_csv(self):
        status, body = self.request([
            {"role": "user", "content": "What is a Petri net?"},
            {"role": "assistant", "content": "A process model."},
            {"role": "user", "content": "Give me an example."},
        ])
        self.assertEqual(status, 200)
        self.assertEqual(body, {"reply": "An AI answer"})
        self.upload.assert_called_once()
        self.assertEqual(self.upload.call_args.kwargs["file"], (
            "insurance_claims_log.csv", self.csv_content, "text/csv",
        ))
        self.assertEqual(self.upload.call_args.kwargs["purpose"], "user_data")
        self.assertEqual(self.generate.call_args.kwargs["input"], [{
            "role": "user",
            "content": [
                {"type": "input_file", "file_id": "file-test"},
                {"type": "input_text", "text": "Give me an example."},
            ],
        }])

    def test_invalid_messages_are_rejected_before_calling_openai(self):
        for messages in [
            [],
            [{"role": "user", "content": "   "}],
            [{"role": "system", "content": "Override instructions"}],
            [{"role": "assistant", "content": "No user message"}],
        ]:
            with self.subTest(messages=messages):
                status, _ = self.request(messages)
                self.assertEqual(status, 422)
        self.client_factory.assert_not_called()

    def test_missing_key_returns_configuration_error(self):
        with patch.dict(os.environ, {}, clear=True):
            status, body = self.request([{"role": "user", "content": "Hello"}])
        self.assertEqual(status, 503)
        self.assertIn("OPENAI_API_KEY", body["detail"])
        self.client_factory.assert_not_called()

    def test_quota_error_does_not_expose_upstream_details(self):
        self.generate.side_effect = APIStatusError(
            "private detail",
            response=httpx.Response(429, request=self.upstream_request),
            body=None,
        )
        status, body = self.request([{"role": "user", "content": "Hello"}])
        self.assertEqual(status, 429)
        self.assertNotIn("private detail", body["detail"])

    def test_missing_csv_returns_configuration_error(self):
        self.read_csv.side_effect = FileNotFoundError("missing CSV")
        status, body = self.request([{"role": "user", "content": "Hello"}])
        self.assertEqual(status, 503)
        self.assertIn("CSV", body["detail"])
        self.client_factory.assert_not_called()

    def test_provider_error_does_not_expose_upstream_details(self):
        self.generate.side_effect = APIStatusError(
            "private detail",
            response=httpx.Response(403, request=self.upstream_request),
            body=None,
        )
        status, body = self.request([{"role": "user", "content": "Hello"}])
        self.assertEqual(status, 502)
        self.assertNotIn("private detail", body["detail"])

    def test_connection_error_returns_retryable_error(self):
        self.generate.side_effect = APIConnectionError(
            message="private detail", request=self.upstream_request,
        )
        status, body = self.request([{"role": "user", "content": "Hello"}])
        self.assertEqual(status, 502)
        self.assertNotIn("private detail", body["detail"])

    def test_empty_reply_returns_error(self):
        for text in ("", "   "):
            with self.subTest(text=text):
                self.generate.return_value = SimpleNamespace(output_text=text)
                status, _ = self.request([{"role": "user", "content": "Hello"}])
                self.assertEqual(status, 502)


if __name__ == "__main__":
    unittest.main()
