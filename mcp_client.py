"""
MCP Client — connects to mcp_server.py and exposes helpers to:
  • list available tools, resources, and prompts
  • call a tool by name
  • read a resource by URI
  • bridge MCP tools into call_llm() via functions.py

Usage (async)
-------------
import asyncio
from mcp_client import MCPClient

async def main():
    async with MCPClient.from_server_script("mcp_server.py") as client:
        tools   = await client.list_tools()
        result  = await client.call_tool("get_weather", {"location": "Paris"})
        schemas = await client.get_openai_tool_schemas()

asyncio.run(main())

Usage (sync convenience wrapper)
---------------------------------
from mcp_client import run_tool

result = run_tool("get_weather", {"location": "Tokyo"})
"""

import asyncio
import sys
from contextlib import asynccontextmanager
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


# ---------------------------------------------------------------------------
# MCPClient
# ---------------------------------------------------------------------------

class MCPClient:
    """Async context-manager wrapper around an MCP ClientSession."""

    def __init__(self, session: ClientSession) -> None:
        self._session = session

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @staticmethod
    @asynccontextmanager
    async def from_server_script(script_path: str = "mcp_server.py"):
        """
        Spin up mcp_server.py as a subprocess and yield a connected MCPClient.

        async with MCPClient.from_server_script("mcp_server.py") as client:
            ...
        """
        params = StdioServerParameters(
            command=sys.executable,
            args=[script_path],
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield MCPClient(session)

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    async def list_tools(self) -> list[dict]:
        """Return a list of tool info dicts: {name, description, inputSchema}."""
        response = await self._session.list_tools()
        return [
            {
                "name": t.name,
                "description": t.description or "",
                "inputSchema": t.inputSchema,
            }
            for t in response.tools
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """Call a tool on the server and return the unwrapped text content."""
        result = await self._session.call_tool(name, arguments or {})
        # Flatten TextContent / other content blocks to a plain value
        if result.content and len(result.content) == 1:
            block = result.content[0]
            if hasattr(block, "text"):
                return block.text # type: ignore
        return [
            block.text if hasattr(block, "text") else block # type: ignore
            for block in result.content
        ]

    # ------------------------------------------------------------------
    # Resources
    # ------------------------------------------------------------------

    async def list_resources(self) -> list[dict]:
        """Return a list of resource info dicts: {uri, name, description}."""
        response = await self._session.list_resources()
        return [
            {
                "uri": str(r.uri),
                "name": r.name,
                "description": r.description or "",
            }
            for r in response.resources
        ]

    async def read_resource(self, uri: str) -> str:
        """Read a resource by URI and return its text content."""
        result = await self._session.read_resource(uri)  # type: ignore[arg-type]
        if result.contents:
            block = result.contents[0]
            if hasattr(block, "text"):
                return block.text # type: ignore
        return ""

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------

    async def list_prompts(self) -> list[dict]:
        """Return a list of prompt info dicts: {name, description}."""
        response = await self._session.list_prompts()
        return [
            {"name": p.name, "description": p.description or ""}
            for p in response.prompts
        ]

    async def get_prompt(self, name: str, arguments: dict[str, str] | None = None) -> str:
        """Render a prompt template and return the text."""
        result = await self._session.get_prompt(name, arguments or {})
        parts = []
        for msg in result.messages:
            content = msg.content
            if hasattr(content, "text"):
                parts.append(content.text) # type: ignore
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Schema helpers (for feeding into call_llm)
    # ------------------------------------------------------------------

    async def get_openai_tool_schemas(self) -> list[dict]:
        """Convert MCP tools to OpenAI function-calling schema format."""
        tools = await self.list_tools()
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["inputSchema"],
                },
            }
            for t in tools
        ]

    async def get_anthropic_tool_schemas(self) -> list[dict]:
        """Convert MCP tools to Anthropic tool schema format."""
        tools = await self.list_tools()
        return [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["inputSchema"],
            }
            for t in tools
        ]


# ---------------------------------------------------------------------------
# Sync convenience helpers
# ---------------------------------------------------------------------------

def run_tool(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    server_script: str = "mcp_server.py",
) -> Any:
    """
    Synchronous helper: start the server, call one tool, return the result.

    result = run_tool("calculator", {"expression": "2 ** 10"})
    """
    async def _run() -> Any:
        async with MCPClient.from_server_script(server_script) as client:
            return await client.call_tool(tool_name, arguments)

    return asyncio.run(_run())


def list_server_tools(server_script: str = "mcp_server.py") -> list[dict]:
    """
    Synchronous helper: return all tools exposed by the server.

    tools = list_server_tools()
    for t in tools:
        print(t["name"], "—", t["description"])
    """
    async def _run() -> list[dict]:
        async with MCPClient.from_server_script(server_script) as client:
            return await client.list_tools()

    return asyncio.run(_run())


# ---------------------------------------------------------------------------
# Quick demo (python mcp_client.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    async def demo() -> None:
        async with MCPClient.from_server_script("mcp_server.py") as client:
            print("=== Tools ===")
            for t in await client.list_tools():
                print(f"  {t['name']}: {t['description']}")

            print("\n=== Resources ===")
            for r in await client.list_resources():
                print(f"  {r['uri']}: {r['description']}")

            print("\n=== Prompts ===")
            for p in await client.list_prompts():
                print(f"  {p['name']}: {p['description']}")

            print("\n=== Call: get_weather(London) ===")
            print(await client.call_tool("get_weather", {"location": "London"}))

            print("\n=== Call: calculator(12 * 34) ===")
            print(await client.call_tool("calculator", {"expression": "12 * 34"}))

            print("\n=== Read resource: info://server ===")
            print(await client.read_resource("info://server"))

            print("\n=== Render prompt: weather_prompt(Tokyo) ===")
            print(await client.get_prompt("weather_prompt", {"location": "Tokyo"}))

    asyncio.run(demo())
