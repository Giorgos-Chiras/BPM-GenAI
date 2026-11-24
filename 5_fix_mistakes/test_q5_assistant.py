"""Offline tests: no API credentials and no paid requests."""

import unittest
import copy
from types import SimpleNamespace as Obj
from unittest.mock import patch

import llm_assistant
import q5_tools


class FakeResponses:
    def __init__(self, responses):
        self.items = list(responses)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        return self.items.pop(0)


class FakeMessages(FakeResponses):
    pass


class FakeOpenAI:
    def __init__(self):
        first = Obj(
            output=[Obj(type="function_call", name="get_error_summary", arguments="{}", call_id="call_1")],
            output_text="",
            usage=Obj(input_tokens=100, output_tokens=20),
        )
        second = Obj(output=[Obj(type="message")], output_text="There are 15 errors.",
                     usage=Obj(input_tokens=120, output_tokens=30))
        self.responses = FakeResponses([first, second])


class FakeClaude:
    def __init__(self):
        first = Obj(content=[Obj(type="tool_use", name="get_error_summary", input={}, id="tool_1")],
                    usage=Obj(input_tokens=90, output_tokens=15))
        second = Obj(content=[Obj(type="text", text="There are 15 errors.")],
                     usage=Obj(input_tokens=100, output_tokens=24))
        self.messages = FakeMessages([first, second])


class Q5AssistantTests(unittest.TestCase):
    def setUp(self):
        self.history = [{"role": "user", "content": "How many timestamp errors were detected?"}]

    def test_openai_uses_responses_api_and_tools(self):
        client = FakeOpenAI()
        with patch("llm_assistant.execute_tool", return_value={"affected_events": 15}):
            answer = llm_assistant.ask(self.history, "openai", client)
        self.assertEqual(answer["reply"], "There are 15 errors.")
        self.assertEqual(answer["tools"][0]["name"], "get_error_summary")
        self.assertEqual(len(client.responses.requests), 2)
        self.assertFalse(client.responses.requests[0]["store"])
        self.assertTrue(any(item.get("type") == "function_call_output" for item in client.responses.requests[1]["input"] if isinstance(item, dict)))

    def test_claude_uses_messages_api_and_tools(self):
        client = FakeClaude()
        with patch("llm_assistant.execute_tool", return_value={"affected_events": 15}):
            answer = llm_assistant.ask(self.history, "claude", client)
        self.assertEqual(answer["reply"], "There are 15 errors.")
        self.assertEqual(answer["tools"][0]["name"], "get_error_summary")
        self.assertEqual(len(client.messages.requests), 2)
        self.assertEqual(client.messages.requests[1]["messages"][-1]["content"][0]["type"], "tool_result")

    def test_both_providers_receive_scope_instructions(self):
        with patch("llm_assistant.execute_tool", return_value={"affected_events": 15}):
            openai_client = FakeOpenAI()
            claude_client = FakeClaude()
            llm_assistant.ask(self.history, "openai", openai_client)
            llm_assistant.ask(self.history, "claude", claude_client)
        openai_prompt = openai_client.responses.requests[0]["instructions"]
        claude_prompt = claude_client.messages.requests[0]["system"]
        self.assertEqual(openai_prompt, claude_prompt)
        self.assertIn("BPM-GenAI is a project combining Process Mining and Generative AI.", openai_prompt)
        self.assertIn("17.94 minutes (tuned Random Forest)", openai_prompt)
        self.assertIn("Be moderately permissive", openai_prompt)
        self.assertIn("decline clearly unrelated requests", openai_prompt)
        self.assertIn("unrelated aside should not", openai_prompt)
        self.assertIn("Use conversation history", openai_prompt)
        self.assertIn("Always use a tool", openai_prompt)
        self.assertIn("get_original_case_details", openai_prompt)
        self.assertIn("Do not ask for a correction method", openai_prompt)
        self.assertIn("When the available data or tools do not support a reliable answer, "
                      "explicitly acknowledge the limitation.", openai_prompt)
        self.assertIn("Do not invent facts, explanations, causes, or numerical results.",
                      openai_prompt)
        self.assertIn("Express uncertainty when justified, but do not unnecessarily "
                      "hedge answers that are reasonably well-supported.", openai_prompt)

    def test_both_providers_receive_structured_rendering_rules(self):
        # Test the actual instructions passed to each API, without paid requests.
        with patch("llm_assistant.execute_tool", return_value={"affected_events": 15}):
            openai_client = FakeOpenAI()
            claude_client = FakeClaude()
            llm_assistant.ask(self.history, "openai", openai_client)
            llm_assistant.ask(self.history, "claude", claude_client)
        for prompt in (
            openai_client.responses.requests[0]["instructions"],
            claude_client.messages.requests[0]["system"],
        ):
            self.assertIn("When those tools succeed, write a concise prose summary", prompt)
            self.assertIn("do not reproduce the result as a Markdown table", prompt)
            self.assertIn("Do not add a Markdown download link", prompt)
            self.assertIn("If a tool fails, explain the failure", prompt)

    def test_both_providers_are_told_tool_traces_are_not_in_prior_chat(self):
        with patch("llm_assistant.execute_tool", return_value={"affected_events": 15}):
            openai_client = FakeOpenAI()
            claude_client = FakeClaude()
            llm_assistant.ask(self.history, "openai", openai_client)
            llm_assistant.ask(self.history, "claude", claude_client)
        for prompt in (
            openai_client.responses.requests[0]["instructions"],
            claude_client.messages.requests[0]["system"],
        ):
            self.assertIn("previous tool calls and tool results are not included", prompt)
            self.assertIn("Do not speculate about past tool usage", prompt)
            self.assertIn("Claim to have called a tool in the current turn only if", prompt)

    def test_project_context_file_is_required(self):
        with patch("llm_assistant.Path.read_text", side_effect=FileNotFoundError("missing")):
            with self.assertRaisesRegex(RuntimeError, "Missing project_context.md"):
                llm_assistant.ask(self.history, "claude", FakeClaude())

    def test_token_counts_include_both_rounds(self):
        with patch("llm_assistant.execute_tool", return_value={"affected_events": 15}):
            result = llm_assistant.ask(self.history, "openai", FakeOpenAI())
        self.assertEqual(result["input_tokens"], 220)
        self.assertEqual(result["output_tokens"], 50)
        self.assertGreater(result["estimated_cost_usd"], 0)

    def test_selected_models_and_price_rates(self):
        self.assertEqual(llm_assistant.MODELS["openai"]["model"], "gpt-6-luna")
        self.assertEqual(llm_assistant.MODELS["claude"]["model"], "claude-haiku-5-5")
        self.assertEqual(llm_assistant.MODELS["openai"]["input_rate"], 0.10)
        self.assertEqual(llm_assistant.MODELS["openai"]["output_rate"], 0.50)

    def test_existing_team_api_key_is_accepted(self):
        import os
        import sys
        from types import ModuleType
        from unittest.mock import Mock
        fake_module = ModuleType("openai")
        fake_module.OpenAI = Mock()
        with patch.dict(os.environ, {"API_KEY": "example", "OPENAI_API_KEY": ""}, clear=True):
            with patch("dotenv.load_dotenv"), patch.dict(sys.modules, {"openai": fake_module}):
                llm_assistant.get_client("openai")
        self.assertEqual(fake_module.OpenAI.call_args.kwargs["api_key"], "example")

    def test_unknown_provider_rejected(self):
        with self.assertRaises(ValueError):
            llm_assistant.ask(self.history, "unsupported", client=object())

    def test_history_requires_final_user_message(self):
        with self.assertRaises(ValueError):
            llm_assistant.ask([{"role": "assistant", "content": "Hello"}], "claude", client=object())

    def test_too_long_message_rejected(self):
        with self.assertRaises(ValueError):
            llm_assistant.ask([{"role": "user", "content": "x" * 12001}], "claude", client=object())

    def test_large_conversation_is_forwarded_to_both_models(self):
        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"Message {i}"}
            for i in range(199)
        ]
        for provider, client in (("openai", FakeOpenAI()), ("claude", FakeClaude())):
            with self.subTest(provider=provider), patch("llm_assistant.execute_tool", return_value={"affected_events": 15}):
                answer = llm_assistant.ask(history, provider, client)
                self.assertEqual(answer["reply"], "There are 15 errors.")
                request = (client.responses.requests[0] if provider == "openai"
                           else client.messages.requests[0])
                self.assertEqual(len(request["input" if provider == "openai" else "messages"]), 199)

    def test_large_total_history_is_rejected_before_api_call(self):
        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 4000}
            for i in range(61)
        ]
        with self.assertRaisesRegex(ValueError, "too large"):
            llm_assistant.ask(history, "openai", client=object())

    def test_maximum_message_count_is_enforced(self):
        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": "hello"}
            for i in range(201)
        ]
        with self.assertRaisesRegex(ValueError, "message limit"):
            llm_assistant.ask(history, "claude", client=object())

    def test_tools_are_allowlisted(self):
        self.assertIn("error", q5_tools.execute_tool("delete_everything", {}))

    def test_extra_arguments_rejected(self):
        self.assertIn("error", q5_tools.execute_tool("get_error_summary", {"unexpected": "1"}))

    def test_ambiguous_arguments_rejected(self):
        self.assertIn("error", q5_tools.execute_tool("run_correction", {}))

    def test_invalid_approach_rejected(self):
        self.assertIn("error", q5_tools.execute_tool("run_correction", {"approach": "imaginary"}))

    def test_raw_case_tool_needs_only_case_id(self):
        tool = next(item for item in q5_tools.TOOLS
                    if item["name"] == "get_original_case_details")
        self.assertEqual(tool["parameters"]["required"], ["case_id"])
        self.assertEqual(set(tool["parameters"]["properties"]), {"case_id"})
        result = q5_tools.execute_tool("get_original_case_details", {"case_id": "Case_5"})
        self.assertEqual(result["events"][3]["recorded_timestamp"], "2026-09-05T13:55:00")
        self.assertIn("error", q5_tools.execute_tool("get_original_case_details", {}))
        self.assertIn("error", q5_tools.execute_tool(
            "get_original_case_details", {"case_id": "Case_5", "approach": "statistical"}))

    def test_both_providers_advertise_raw_case_tool(self):
        with patch("llm_assistant.execute_tool", return_value={"affected_events": 15}):
            openai_client = FakeOpenAI()
            claude_client = FakeClaude()
            llm_assistant.ask(self.history, "openai", openai_client)
            llm_assistant.ask(self.history, "claude", claude_client)
        openai_names = {tool["name"] for tool in openai_client.responses.requests[0]["tools"]}
        claude_names = {tool["name"] for tool in claude_client.messages.requests[0]["tools"]}
        self.assertIn("get_original_case_details", openai_names)
        self.assertIn("get_original_case_details", claude_names)

    def test_actual_tool_function_with_mock(self):
        with patch.dict(q5_tools.FUNCTIONS, {"get_error_summary": lambda: {"affected_events": 15}}):
            self.assertEqual(q5_tools.execute_tool("get_error_summary", {})["affected_events"], 15)


if __name__ == "__main__":
    unittest.main()
