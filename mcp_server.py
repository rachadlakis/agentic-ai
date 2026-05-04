"""
MCP Server — exposes tools from tools.py over the Model Context Protocol.

Run standalone (stdio transport, used by mcp_client.py):
    python mcp_server.py

Run with HTTP/SSE transport (for remote clients):
    python mcp_server.py --transport sse --port 8000
"""

import argparse
from mcp.server.fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Create the server
# ---------------------------------------------------------------------------

mcp = FastMCP(
    name="agentic-ai-tools",
    instructions="A collection of tools for weather, calculation, and web search.",
)


# ---------------------------------------------------------------------------
# Register tools
# (Mirrors the @tool functions in tools.py — kept here so the server is
#  self-contained and can be started as a subprocess by the client.)
# ---------------------------------------------------------------------------

@mcp.tool()
def get_weather(location: str, unit: str = "celsius") -> str:
    """Get the current weather for a given location."""
    return f"Weather in {location}: 22°{unit[0].upper()}, sunny"


@mcp.tool()
def calculator(expression: str) -> str:
    """Evaluate a safe arithmetic expression and return the result as a string."""
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return "Error: unsupported characters in expression"
    try:
        return str(eval(expression, {"__builtins__": {}}))  # noqa: S307
    except Exception as e:
        return f"Error: {e}"


@mcp.tool()
def search_web(query: str) -> str:
    """Simulate a web search and return a placeholder result."""
    return f"[Search results for '{query}' would appear here]"


# ---------------------------------------------------------------------------
# Resources (read-only data the client can request)
# ---------------------------------------------------------------------------

@mcp.resource("info://server")
def server_info() -> str:
    """Returns a short description of this MCP server."""
    return (
        "agentic-ai-tools MCP server.\n"
        "Available tools: get_weather, calculator, search_web\n"
    )


# ---------------------------------------------------------------------------
# Prompts (reusable prompt templates)
# ---------------------------------------------------------------------------

@mcp.prompt()
def weather_prompt(location: str) -> str:
    """Generate a prompt asking about the weather in a location."""
    return f"What is the current weather in {location}?"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MCP tool server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse"],
        default="stdio",
        help="Transport to use (default: stdio)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for SSE transport (default: 8000)",
    )
    args = parser.parse_args()

    if args.transport == "sse":
        mcp.run(transport="sse", port=args.port)
    else:
        mcp.run(transport="stdio")
