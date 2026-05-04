"""
Streamlit UI — test all agentic-ai features from the browser.

Run:
    streamlit run app.py
"""

import asyncio
import json
import os

import streamlit as st
from dotenv import load_dotenv

from utils import call_llm, parse_response
from tools import registry, get_tools, execute_tool
from mcp_client import MCPClient
from planner import create_plan, execute_plan, finish

load_dotenv()

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Agentic AI Tester",
    page_icon="🤖",
    layout="wide",
)
st.title("🤖 Agentic AI Tester")

# ---------------------------------------------------------------------------
# Sidebar — shared provider settings
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Provider Settings")
    provider = st.selectbox("Provider", ["openai", "anthropic", "gemini"])

    model_defaults = {
        "openai": "gpt-4o-mini",
        "anthropic": "claude-3-5-haiku-20241022",
        "gemini": "gemini-2.0-flash",
    }
    model = st.text_input("Model", value=model_defaults[provider])

    env_key_names = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }
    env_var = env_key_names[provider]
    api_key_input = st.text_input(
        f"API Key ({env_var})",
        value=os.environ.get(env_var, ""),
        type="password",
    )
    api_key = api_key_input or None  # fall back to env var in utils.py

    st.divider()
    st.caption("Keys are never stored or sent anywhere except the chosen provider API.")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_chat, tab_tools, tab_mcp, tab_planner = st.tabs(
    ["💬 Chat / LLM", "🔧 Tools", "🔌 MCP", "🗺️ Planner"]
)


# ===========================================================================
# TAB 1 — Chat / LLM
# ===========================================================================

with tab_chat:
    st.subheader("Direct LLM Call")
    st.caption("Send a message to the selected provider and inspect the raw response.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []   # list of {"role", "content"}

    # Display history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Type your message…")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Calling LLM…"):
                try:
                    if provider == "gemini":
                        # Gemini uses a different message format
                        messages = [
                            {
                                "role": "user" if m["role"] == "user" else "model",
                                "parts": [{"text": m["content"]}],
                            }
                            for m in st.session_state.chat_history
                        ]
                    else:
                        messages = list(st.session_state.chat_history)

                    result = call_llm(
                        provider,
                        messages,
                        model=model,
                        api_key=api_key,
                    )

                    response_text = (
                        result["content"]
                        if result["type"] == "text"
                        else f"**Response type:** `{result['type']}`\n\n"
                             + "```json\n" + json.dumps(result["content"], indent=2) + "\n```"
                    )
                    st.markdown(response_text)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": response_text}
                    )

                    with st.expander("Raw response"):
                        st.json(result["raw"])

                except Exception as exc:
                    st.error(f"Error: {exc}")

    if st.button("Clear chat", key="clear_chat"):
        st.session_state.chat_history = []
        st.rerun()


# ===========================================================================
# TAB 2 — Tools
# ===========================================================================

with tab_tools:
    st.subheader("Registered Tools")

    col_list, col_run = st.columns([1, 1])

    with col_list:
        st.markdown("**Available tools**")
        if registry.names:
            for name, fn in registry.tools.items():
                with st.expander(f"`{name}`"):
                    st.caption(fn.__doc__ or "No description.")
                    st.json(
                        get_tools("openai", names=[name])[0]["function"]["parameters"]
                    )
        else:
            st.info("No tools registered.")

    with col_run:
        st.markdown("**Run a tool directly**")
        tool_name = st.selectbox("Tool", registry.names if registry.names else ["(none)"])
        args_input = st.text_area(
            "Arguments (JSON)",
            value="{}",
            height=120,
            help='e.g. {"location": "Paris"}',
        )
        if st.button("Run tool"):
            try:
                args = json.loads(args_input)
                result = execute_tool(tool_name, args)
                st.success(f"Result: {result}")
            except Exception as exc:
                st.error(f"Error: {exc}")

        st.divider()
        st.markdown("**Generated schemas**")
        schema_provider = st.selectbox("Schema format", ["openai", "anthropic", "gemini"])
        if registry.names:
            st.json(get_tools(schema_provider))


# ===========================================================================
# TAB 3 — MCP
# ===========================================================================

with tab_mcp:
    st.subheader("MCP Server Inspector")
    st.caption("Connects to `mcp_server.py` via stdio.")

    async def _mcp_list():
        async with MCPClient.from_server_script("mcp_server.py") as client:
            return {
                "tools": await client.list_tools(),
                "resources": await client.list_resources(),
                "prompts": await client.list_prompts(),
            }

    async def _mcp_call(tool: str, args: dict):
        async with MCPClient.from_server_script("mcp_server.py") as client:
            return await client.call_tool(tool, args)

    async def _mcp_resource(uri: str):
        async with MCPClient.from_server_script("mcp_server.py") as client:
            return await client.read_resource(uri)

    async def _mcp_prompt(name: str, args: dict):
        async with MCPClient.from_server_script("mcp_server.py") as client:
            return await client.get_prompt(name, args)

    if st.button("Connect & Inspect"):
        with st.spinner("Connecting to MCP server…"):
            try:
                info = asyncio.run(_mcp_list())
                st.session_state.mcp_info = info
            except Exception as exc:
                st.error(f"Error: {exc}")

    if "mcp_info" in st.session_state:
        info = st.session_state.mcp_info

        st.markdown("**Tools**")
        st.json(info["tools"])

        st.markdown("**Resources**")
        st.json(info["resources"])

        st.markdown("**Prompts**")
        st.json(info["prompts"])

        st.divider()
        mcp_col1, mcp_col2 = st.columns(2)

        with mcp_col1:
            st.markdown("**Call a tool**")
            mcp_tool = st.selectbox(
                "MCP Tool", [t["name"] for t in info["tools"]], key="mcp_tool"
            )
            mcp_args = st.text_area("Arguments (JSON)", value="{}", key="mcp_args")
            if st.button("Call MCP tool"):
                try:
                    res = asyncio.run(_mcp_call(mcp_tool, json.loads(mcp_args)))
                    st.success(res)
                except Exception as exc:
                    st.error(f"Error: {exc}")

        with mcp_col2:
            st.markdown("**Read a resource**")
            mcp_uri = st.selectbox(
                "Resource URI", [r["uri"] for r in info["resources"]], key="mcp_uri"
            )
            if st.button("Read resource"):
                try:
                    res = asyncio.run(_mcp_resource(mcp_uri))
                    st.text(res)
                except Exception as exc:
                    st.error(f"Error: {exc}")

            st.markdown("**Render a prompt**")
            mcp_prompt_name = st.selectbox(
                "Prompt", [p["name"] for p in info["prompts"]], key="mcp_prompt"
            )
            mcp_prompt_args = st.text_area(
                "Prompt args (JSON)", value='{"location": "Tokyo"}', key="mcp_prompt_args"
            )
            if st.button("Render prompt"):
                try:
                    res = asyncio.run(
                        _mcp_prompt(mcp_prompt_name, json.loads(mcp_prompt_args))
                    )
                    st.info(res)
                except Exception as exc:
                    st.error(f"Error: {exc}")


# ===========================================================================
# TAB 4 — Planner
# ===========================================================================

with tab_planner:
    st.subheader("Plan-and-Execute Agent")
    st.caption("The LLM decomposes your task into steps, executes them, then summarises.")

    task_input = st.text_area(
        "Task",
        placeholder="e.g. What is the weather in Paris and what is 15% tip on a $48 bill?",
        height=100,
    )

    col_plan, col_exec = st.columns(2)

    with col_plan:
        if st.button("1 — Create Plan", use_container_width=True):
            if not task_input.strip():
                st.warning("Please enter a task first.")
            else:
                with st.spinner("Planning…"):
                    try:
                        plan = create_plan(
                            task_input, provider=provider, model=model, api_key=api_key
                        )
                        st.session_state.plan = plan
                    except Exception as exc:
                        st.error(f"Planning failed: {exc}")

    with col_exec:
        if st.button("2 — Execute & Finish", use_container_width=True):
            if "plan" not in st.session_state:
                st.warning("Create a plan first.")
            else:
                with st.spinner("Executing…"):
                    try:
                        plan = execute_plan(
                            st.session_state.plan,
                            provider=provider,
                            model=model,
                            api_key=api_key,
                        )
                        answer = finish(
                            plan,
                            provider=provider,
                            model=model,
                            api_key=api_key,
                        )
                        plan.final_answer = answer
                        st.session_state.plan = plan
                    except Exception as exc:
                        st.error(f"Execution failed: {exc}")

    # Display plan + results
    if "plan" in st.session_state:
        plan = st.session_state.plan
        st.divider()

        st.markdown("**Steps**")
        for step in plan.steps:
            icon = {"pending": "⏳", "done": "✅", "failed": "❌"}.get(step.status, "⏳")
            tool_badge = f" — tool: `{step.tool_name}`" if step.tool_name else " — reason"
            with st.expander(f"{icon} Step {step.number}: {step.description}{tool_badge}"):
                if step.result:
                    st.markdown(f"**Result:** {step.result}")
                else:
                    st.caption("Not executed yet.")

        if plan.final_answer:
            st.divider()
            st.markdown("**Final Answer**")
            st.success(plan.final_answer)

    if "plan" in st.session_state and st.button("Clear plan"):
        del st.session_state.plan
        st.rerun()
