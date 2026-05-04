"""
Tool (function-calling) definitions and helpers.

Tools are registered on a ToolRegistry instance — no hidden module-level dict.

Usage
-----
from tools import registry, get_tools, execute_tool

@registry.tool
def get_weather(location: str, unit: str = "celsius") -> str:
    \"\"\"Get the current weather for a location.\"\"\"
    return f"Weather in {location}: 22°{unit[0].upper()}, sunny"

# Build schemas for a provider
openai_tools    = registry.get_schemas("openai")
anthropic_tools = registry.get_schemas("anthropic")
gemini_tools    = registry.get_schemas("gemini")

# Execute a tool by name + args dict (from the LLM response)
result = registry.execute("get_weather", {"location": "Paris"})

# Module-level shortcuts (delegate to the default registry)
result = execute_tool("get_weather", {"location": "Paris"})
schemas = get_tools("openai")
"""

import inspect
import json
from typing import Any, Callable, get_type_hints

# Mapping from Python types to JSON Schema types
_PY_TO_JSON: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


# ---------------------------------------------------------------------------
# Schema builders (pure functions, no global state)
# ---------------------------------------------------------------------------

def _build_parameters(fn: Callable) -> tuple[dict, list[str]]:
    hints = get_type_hints(fn)
    hints.pop("return", None)
    sig = inspect.signature(fn)

    properties: dict[str, dict] = {}
    required: list[str] = []

    for name, param in sig.parameters.items():
        py_type = hints.get(name, str)
        json_type = _PY_TO_JSON.get(py_type, "string")
        properties[name] = {"type": json_type, "description": name.replace("_", " ")}
        if param.default is inspect.Parameter.empty:
            required.append(name)

    return properties, required


def _to_openai_schema(fn: Callable) -> dict:
    props, req = _build_parameters(fn)
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": (fn.__doc__ or "").strip(),
            "parameters": {"type": "object", "properties": props, "required": req},
        },
    }


def _to_anthropic_schema(fn: Callable) -> dict:
    props, req = _build_parameters(fn)
    return {
        "name": fn.__name__,
        "description": (fn.__doc__ or "").strip(),
        "input_schema": {"type": "object", "properties": props, "required": req},
    }


def _to_gemini_schema(fn: Callable) -> dict:
    props, req = _build_parameters(fn)
    return {
        "functionDeclarations": [
            {
                "name": fn.__name__,
                "description": (fn.__doc__ or "").strip(),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {k: {"type": v["type"].upper()} for k, v in props.items()},
                    "required": req,
                },
            }
        ]
    }


_SCHEMA_BUILDERS: dict[str, Callable[[Callable], dict]] = {
    "openai": _to_openai_schema,
    "anthropic": _to_anthropic_schema,
    "gemini": _to_gemini_schema,
}


# ---------------------------------------------------------------------------
# ToolRegistry — explicit, inspectable, no hidden global state
# ---------------------------------------------------------------------------

class ToolRegistry:
    """
    Holds a named collection of callable tools and exposes helpers to
    generate provider schemas and execute tools by name.

    Create as many registries as you like (e.g. one per agent).
    """

    def __init__(self) -> None:
        self._tools: dict[str, Callable] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def tool(self, fn: Callable) -> Callable:
        """Decorator: add *fn* to this registry."""
        self._tools[fn.__name__] = fn
        return fn

    def add(self, fn: Callable, name: str | None = None) -> None:
        """Explicitly add a function (no decorator needed)."""
        self._tools[name or fn.__name__] = fn

    def remove(self, name: str) -> None:
        """Remove a tool by name."""
        self._tools.pop(name, None)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def names(self) -> list[str]:
        """List of registered tool names."""
        return list(self._tools)

    @property
    def tools(self) -> dict[str, Callable]:
        """Read-only view of {name: fn} pairs."""
        return dict(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    # ------------------------------------------------------------------
    # Schema generation
    # ------------------------------------------------------------------

    def get_schemas(
        self, provider: str, names: list[str] | None = None
    ) -> list[dict]:
        """
        Return a list of tool schemas for the given provider.

        Parameters
        ----------
        provider : "openai" | "anthropic" | "gemini"
        names    : optional subset; defaults to all registered tools
        """
        provider = provider.lower()
        if provider not in _SCHEMA_BUILDERS:
            raise ValueError(
                f"Unknown provider '{provider}'. Choose from: {list(_SCHEMA_BUILDERS)}"
            )
        build = _SCHEMA_BUILDERS[provider]
        fns = [self._tools[n] for n in (names or self._tools)]
        return [build(fn) for fn in fns]

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(self, name: str, arguments: dict[str, Any] | str) -> Any:
        """
        Call a registered tool by name.

        Parameters
        ----------
        name      : tool name
        arguments : kwargs dict, or a JSON string
        """
        if name not in self._tools:
            raise ValueError(
                f"Tool '{name}' not found in this registry. Available: {self.names}"
            )
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        return self._tools[name](**arguments)  # type: ignore[arg-type]

    def execute_calls(self, provider: str, tool_calls: list[dict]) -> list[dict]:
        """
        Execute all tool calls from parse_response()["content"].

        Returns a list of dicts: {name, arguments, result}.
        """
        results = []
        for tc in tool_calls:
            if provider == "openai":
                fn_info = tc["function"]
                name = fn_info["name"]
                args = fn_info.get("arguments", {})
            elif provider == "anthropic":
                name = tc["name"]
                args = tc.get("input", {})
            elif provider == "gemini":
                fc = tc.get("functionCall", {})
                name = fc.get("name", "")
                args = fc.get("args", {})
            else:
                raise ValueError(f"Unknown provider '{provider}'")
            result = self.execute(name, args)
            results.append({"name": name, "arguments": args, "result": result})
        return results


# ---------------------------------------------------------------------------
# Default registry (used by module-level shortcuts and example tools)
# ---------------------------------------------------------------------------

registry = ToolRegistry()


# ---------------------------------------------------------------------------
# Module-level shortcuts — delegate to the default registry
# ---------------------------------------------------------------------------

def get_tools(provider: str, names: list[str] | None = None) -> list[dict]:
    """Shortcut: registry.get_schemas(provider, names)."""
    return registry.get_schemas(provider, names)


def execute_tool(name: str, arguments: dict[str, Any] | str) -> Any:
    """Shortcut: registry.execute(name, arguments)."""
    return registry.execute(name, arguments)


def execute_tool_calls(provider: str, tool_calls: list[dict]) -> list[dict]:
    """Shortcut: registry.execute_calls(provider, tool_calls)."""
    return registry.execute_calls(provider, tool_calls)


# ---------------------------------------------------------------------------
# Example tools — registered on the default registry
# (remove or replace with your own)
# ---------------------------------------------------------------------------

@registry.tool
def get_weather(location: str, unit: str = "celsius") -> str:
    """Get the current weather for a given location."""
    return f"Weather in {location}: 22°{unit[0].upper()}, sunny"


@registry.tool
def calculator(expression: str) -> str:
    """Evaluate a safe arithmetic expression and return the result."""
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return "Error: unsupported characters in expression"
    try:
        return str(eval(expression, {"__builtins__": {}}))  # noqa: S307
    except Exception as e:
        return f"Error: {e}"


@registry.tool
def search_web(query: str) -> str:
    """Simulate a web search and return a placeholder result."""
    return f"[Search results for '{query}' would appear here]"
