"""Tool-calling parity for InferenceEngine.chat (code connection method)."""
import json
import unittest

try:
    import torch  # noqa: F401
except ImportError:
    raise unittest.SkipTest("requires torch")

from llmforge.inference import InferenceEngine
from llmforge.tool_calling import ChatResult, ToolCallError, parse_tool_calls
from llmforge.tool_parsers.json_tools import parse_tool_call

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}]


class FakeTokenizer:
    has_tool_calling = True
    tool_call_start = "<tool_call>"
    tool_call_end = "</tool_call>"
    tool_parser = staticmethod(parse_tool_call)

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def apply_chat_template(self, messages, add_generation_prompt=True,
                            tokenize=False, tools=None):
        self.prompts.append((messages, tools))
        return "prompt"

    def encode(self, text, add_special_tokens=True):
        return [1]

    def decode(self, ids, skip_special_tokens=True):
        return self.replies.pop(0)


def make_engine(replies, has_tool_calling=True):
    engine = InferenceEngine.__new__(InferenceEngine)
    engine.tokenizer = FakeTokenizer(replies)
    engine.tokenizer.has_tool_calling = has_tool_calling
    engine._generate_ids = lambda ids, max_tokens, temperature: [1]
    return engine


class TestChatTools(unittest.TestCase):
    def test_no_tools_returns_plain_string(self):
        engine = make_engine(["hello"])
        self.assertEqual(engine.chat([{"role": "user", "content": "hi"}]), "hello")

    def test_valid_call_structured(self):
        raw = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
        engine = make_engine([raw])
        result = engine.chat(
            [{"role": "user", "content": "Weather in Paris?"}], tools=TOOLS
        )
        self.assertIsInstance(result, ChatResult)
        self.assertEqual(result.content, "")
        self.assertEqual(len(result.tool_calls), 1)
        call = result.tool_calls[0]
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "get_weather")
        self.assertEqual(call["function"]["arguments"], {"city": "Paris"})
        # tools were passed into the chat template
        self.assertEqual(engine.tokenizer.prompts[0][1], TOOLS)

    def test_malformed_call_repaired_once(self):
        bad = '<tool_call>{"name": "get_weather", "arguments": {}}</tool_call>'
        good = '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
        engine = make_engine([bad, good])
        result = engine.chat([{"role": "user", "content": "x"}], tools=TOOLS)
        self.assertEqual(
            result.tool_calls[0]["function"]["arguments"], {"city": "Paris"}
        )
        # repair prompt carried the validation error back
        retry_messages = engine.tokenizer.prompts[1][0]
        self.assertIn("missing required argument", retry_messages[-1]["content"])

    def test_unknown_function_rejected_after_retry(self):
        bad = '<tool_call>{"name": "launch_missiles", "arguments": {}}</tool_call>'
        engine = make_engine([bad, bad])
        with self.assertRaises(ToolCallError):
            engine.chat([{"role": "user", "content": "x"}], tools=TOOLS)

    def test_no_tool_calling_model_errors(self):
        engine = make_engine(["hi"], has_tool_calling=False)
        with self.assertRaisesRegex(ValueError, "does not support tool calling"):
            engine.chat([{"role": "user", "content": "x"}], tools=TOOLS)

    def test_plain_answer_with_tools(self):
        engine = make_engine(["It is sunny."])
        result = engine.chat([{"role": "user", "content": "x"}], tools=TOOLS)
        self.assertEqual(result.content, "It is sunny.")
        self.assertEqual(result.tool_calls, [])


class TestValidation(unittest.TestCase):
    def test_wrong_type_and_unknown_arg(self):
        with self.assertRaises(ToolCallError):
            parse_tool_calls(
                '<tool_call>{"name":"get_weather","arguments":{"city":3}}</tool_call>',
                TOOLS, parser=parse_tool_call,
                start="<tool_call>", end="</tool_call>",
            )
        with self.assertRaises(ToolCallError):
            parse_tool_calls(
                '<tool_call>{"name":"get_weather","arguments":{"city":"P","x":1}}</tool_call>',
                TOOLS, parser=parse_tool_call,
                start="<tool_call>", end="</tool_call>",
            )

    def test_arguments_as_json_string(self):
        content, calls = parse_tool_calls(
            '<tool_call>' + json.dumps(
                {"name": "get_weather", "arguments": '{"city": "Paris"}'}
            ) + '</tool_call>',
            TOOLS, parser=parse_tool_call,
            start="<tool_call>", end="</tool_call>",
        )
        self.assertEqual(calls[0]["function"]["arguments"], {"city": "Paris"})


if __name__ == "__main__":
    unittest.main()
