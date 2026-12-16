"""Tool-call parsing and schema validation for the code connection method.

llmforge only *proposes* structured calls; executing them (and any
permission or offline/online decision) stays with the calling app.
"""
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ChatResult:
    """Structured chat result returned when tools are passed."""

    content: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)


class ToolCallError(ValueError):
    """A proposed tool call did not parse or failed validation."""


def _tool_schemas(tools):
    schemas = {}
    for tool in tools or []:
        if not isinstance(tool, dict):
            raise ToolCallError(f"tool definition is not an object: {tool!r}")
        fn = tool.get("function", tool)
        name = fn.get("name") if isinstance(fn, dict) else None
        if not name:
            raise ToolCallError(f"tool definition has no function name: {tool!r}")
        schemas[name] = fn.get("parameters") or {"type": "object", "properties": {}}
    return schemas


_TYPES = {
    "string": str,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _check_type(name, value, schema):
    kind = schema.get("type")
    if kind is None:
        return
    if kind == "integer":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif kind == "number":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif kind in _TYPES:
        ok = isinstance(value, _TYPES[kind])
        if kind == "boolean":
            ok = isinstance(value, bool)
    else:
        return  # unknown schema type: don't invent a failure
    if not ok:
        raise ToolCallError(
            f"argument {name!r} must be {kind}, got {type(value).__name__}"
        )
    if "enum" in schema and value not in schema["enum"]:
        raise ToolCallError(f"argument {name!r} must be one of {schema['enum']!r}")


def validate_tool_call(call, tools):
    """Validate one parsed call against the tool schemas; return it
    normalized as {"id", "type": "function", "function": {name, arguments}}.
    """
    schemas = _tool_schemas(tools)
    if isinstance(call, list):
        raise ToolCallError("expected a single tool call object, got a list")
    if not isinstance(call, dict):
        raise ToolCallError(f"tool call is not an object: {call!r}")
    fn = call.get("function", call)
    if not isinstance(fn, dict):
        raise ToolCallError(f"tool call function is not an object: {call!r}")
    name = fn.get("name")
    if name not in schemas:
        raise ToolCallError(
            f"unknown function {name!r}; available: {sorted(schemas)}"
        )
    arguments = fn.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError as e:
            raise ToolCallError(f"arguments for {name!r} are not valid JSON: {e}")
    if not isinstance(arguments, dict):
        raise ToolCallError(f"arguments for {name!r} must be an object")
    schema = schemas[name]
    properties = schema.get("properties") or {}
    for required in schema.get("required") or []:
        if required not in arguments:
            raise ToolCallError(f"missing required argument {required!r} for {name!r}")
    for key, value in arguments.items():
        if key in properties:
            _check_type(key, value, properties[key])
        elif schema.get("additionalProperties") is False:
            raise ToolCallError(f"unknown argument {key!r} for {name!r}")
    return {
        "id": call.get("id") or f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def parse_tool_calls(text, tools, parser: Optional[Callable] = None,
                     start: Optional[str] = None, end: Optional[str] = None):
    """Split generated text into (content, validated tool_calls).

    Tool-call spans are the text between the model's start/end markers,
    parsed with the tokenizer's existing tool parser. Text outside the
    markers is the content. A malformed span raises ToolCallError.
    """
    if not start or start not in text:
        return text.strip(), []
    content_parts = []
    calls = []
    rest = text
    while start in rest:
        before, _, rest = rest.partition(start)
        content_parts.append(before)
        if end and end in rest:
            span, _, rest = rest.partition(end)
        else:
            span, rest = rest, ""
        span = span.strip()
        if not span:
            continue
        try:
            parsed = parser(span, tools) if parser else json.loads(span)
        except ToolCallError:
            raise
        except Exception as e:
            raise ToolCallError(f"could not parse tool call {span!r}: {e}") from e
        if isinstance(parsed, list):
            calls.extend(validate_tool_call(c, tools) for c in parsed)
        else:
            calls.append(validate_tool_call(parsed, tools))
    content_parts.append(rest)
    return "".join(content_parts).strip(), calls
