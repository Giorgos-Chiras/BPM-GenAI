"""Regression tests for generous Question 5 chat-history limits."""

import unittest
from unittest.mock import patch

from pydantic import ValidationError

from q5_app import ChatRequest, q5_chat


class Q5HistoryTests(unittest.TestCase):
    def test_long_conversation_reaches_backend(self):
        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"Message {i}"}
            for i in range(25)
        ]
        request = ChatRequest(provider="claude", messages=history)
        answer = {"reply": "Continued", "provider": "claude", "model": "claude-haiku-5-5",
                  "tools": [], "input_tokens": 50, "output_tokens": 10,
                  "seconds": 1.0, "model_seconds": 0.9, "estimated_cost_usd": 0.00001}
        with patch("q5_app.ask", return_value=answer) as mocked, patch("q5_app.save_usage"):
            self.assertEqual(q5_chat(request)["reply"], "Continued")
        self.assertEqual(len(mocked.call_args.args[0]), 25)

    def test_199_messages_and_long_message_are_allowed(self):
        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 1000}
            for i in range(199)
        ]
        request = ChatRequest(provider="openai", messages=history)
        self.assertEqual(len(request.messages), 199)
        longer = ChatRequest(provider="openai", messages=[{"role": "user", "content": "x" * 3000}])
        self.assertEqual(len(longer.messages[0].content), 3000)

    def test_message_and_history_bounds(self):
        with self.assertRaises(ValidationError):
            ChatRequest(provider="claude", messages=[{"role": "user", "content": "x" * 12001}])
        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": "hello"}
            for i in range(201)
        ]
        with self.assertRaises(ValidationError):
            ChatRequest(provider="openai", messages=history)


if __name__ == "__main__":
    unittest.main()
