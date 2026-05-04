# Agentic AI

A lightweight, dependency-minimal framework for building agentic AI applications using raw HTTP requests — no SDKs required (except MCP).

Supports **OpenAI**, **Anthropic**, and **Google Gemini** out of the box.

---

## Project Structure

```
agentic-ai/
├── utils.py          # LLM caller — raw httpx requests, unified response parsing
├── tools.py          # ToolRegistry — define, register, and execute tools
├── mcp_server.py     # MCP server — exposes tools over the Model Context Protocol
├── mcp_client.py     # MCP client — connects to the server, calls tools/resources/prompts
├── planner.py        # Plan-and-Execute agent — multi-step task decomposition
├── app.py            # Streamlit UI — browser-based tester for all features
├── .env              # API keys (not committed)
└── requirements.txt
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API keys

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GEMINI_API_KEY=AIza...
```

---

## Usage

### Run the UI

```bash
streamlit run app.py
```

Opens at `http://localhost:8501` with four tabs:

| Tab | What it does |
|---|---|
| 💬 **Chat / LLM** | Send messages to any provider, inspect response type and raw JSON |
| 🔧 **Tools** | Browse registered tools, run them with custom args, preview schemas |
| 🔌 **MCP** | Connect to the MCP server, call tools, read resources, render prompts |
| 🗺️ **Planner** | Run the Plan-and-Execute agent, inspect each step and the final answer |

---

## Modules

### `utils.py` — LLM Caller

Calls any provider over raw HTTP and normalises the response into:

```python
{
    "type":    "text" | "tool_call" | "refusal" | "unknown",
    "content": str | list,
    "raw":     dict   # original provider JSON
}
```

```python
from utils import call_llm

result = call_llm("openai", [{"role": "user", "content": "Hello"}])
result = call_llm("anthropic", [{"role": "user", "content": "Hello"}])
result = call_llm("gemini", [{"role": "user", "parts": [{"text": "Hello"}]}])

print(result["type"])     # "text"
print(result["content"])  # "Hello! How can I help..."
```

---

### `tools.py` — ToolRegistry

Tools are registered on an explicit `ToolRegistry` instance — no hidden global state.

```python
from tools import registry, get_tools, execute_tool

@registry.tool
def get_weather(location: str, unit: str = "celsius") -> str:
    """Get the current weather for a given location."""
    return f"Weather in {location}: 22°{unit[0].upper()}, sunny"

# Generate schemas for any provider
schemas = registry.get_schemas("openai")    # or "anthropic" / "gemini"

# Execute a tool by name
result = registry.execute("get_weather", {"location": "Paris"})

# Module-level shortcuts (use the default registry)
result = execute_tool("get_weather", {"location": "Paris"})
schemas = get_tools("openai")
```

**`ToolRegistry` API:**

| Method / Property | Description |
|---|---|
| `@registry.tool` | Decorator — register a function |
| `registry.add(fn)` | Register without decorator |
| `registry.remove(name)` | Unregister a tool |
| `registry.names` | `list[str]` of registered names |
| `registry.tools` | `dict[name, fn]` copy |
| `name in registry` | Membership check |
| `registry.get_schemas(provider)` | Build provider-specific JSON schemas |
| `registry.execute(name, args)` | Call a tool by name |
| `registry.execute_calls(provider, calls)` | Batch-execute LLM tool-call responses |

---

### `mcp_server.py` — MCP Server

Exposes tools, resources, and prompts over the [Model Context Protocol](https://modelcontextprotocol.io).

```bash
# stdio (default — used by mcp_client.py as a subprocess)
python mcp_server.py

# HTTP/SSE (for remote clients)
python mcp_server.py --transport sse --port 8000
```

Registered items:

| Kind | Name | Description |
|---|---|---|
| Tool | `get_weather` | Current weather for a location |
| Tool | `calculator` | Safe arithmetic evaluation |
| Tool | `search_web` | Simulated web search |
| Resource | `info://server` | Server description text |
| Prompt | `weather_prompt` | Weather query template |

---

### `mcp_client.py` — MCP Client

Connects to `mcp_server.py` as a subprocess over stdio.

```python
import asyncio
from mcp_client import MCPClient, run_tool, list_server_tools

# Async
async def main():
    async with MCPClient.from_server_script("mcp_server.py") as client:
        tools   = await client.list_tools()
        result  = await client.call_tool("calculator", {"expression": "12 * 34"})
        schemas = await client.get_openai_tool_schemas()  # feed into call_llm()

asyncio.run(main())

# Sync convenience helpers
result = run_tool("get_weather", {"location": "Tokyo"})
tools  = list_server_tools()
```

---

### `planner.py` — Plan-and-Execute Agent

Breaks a task into ordered steps, executes each one (tool call or LLM reasoning), then synthesises a final answer.

```
Task ──► PLAN (1 LLM call) ──► EXECUTE (step by step) ──► FINISH (1 LLM call)
```

```python
from planner import run_task, create_plan, execute_plan, finish

# All-in-one
answer = run_task(
    task="What is the weather in Paris and what is 15% tip on a $48 bill?",
    provider="openai",
    model="gpt-4o-mini",
)

# Step by step (inspect / edit the plan before running)
plan   = create_plan(task, provider="openai")
plan   = execute_plan(plan, provider="openai")
answer = finish(plan, provider="openai")
```

Each `Step` has a `status` of `pending` → `done` | `failed` and stores its `result`.

---

## Providers & Message Formats

| Provider | Message format |
|---|---|
| OpenAI | `[{"role": "user", "content": "..."}]` |
| Anthropic | `[{"role": "user", "content": "..."}]` |
| Gemini | `[{"role": "user", "parts": [{"text": "..."}]}]` |

Default models: `gpt-4o-mini`, `claude-3-5-haiku-20241022`, `gemini-2.0-flash`.
