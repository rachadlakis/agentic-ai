"""
Plan-and-Execute agent.

Flow
----
1. PLAN   — call the LLM once to break the task into ordered steps (JSON).
2. EXECUTE — for each step, either call a tool or ask the LLM to reason.
3. FINISH  — call the LLM once more to produce a final human-readable answer
              using all collected step results.

Usage
-----
from planner import run_task

answer = run_task(
    task="What is the weather in Paris and what is 15% tip on a $48 bill?",
    provider="openai",
    model="gpt-4o-mini",
)
print(answer)
"""

import json
from typing import Any

from pydantic import BaseModel, Field

from utils import call_llm
from tools import registry, execute_tool, get_tools


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

class Step(BaseModel):
    number: int
    description: str
    tool_name: str | None = Field(
        default=None,
        description="Name of the tool to call, or null for an LLM reasoning step.",
    )
    tool_args: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments to pass to the tool.",
    )
    result: str | None = None
    status: str = "pending"   # pending | done | failed


class Plan(BaseModel):
    task: str
    steps: list[Step]
    final_answer: str | None = None


# ---------------------------------------------------------------------------
# Step 1 — create plan
# ---------------------------------------------------------------------------

_PLAN_SYSTEM = """You are a planning assistant.
Given a task, return ONLY a JSON object (no markdown fences) with this shape:
{
  "steps": [
    {
      "number": 1,
      "description": "brief human-readable description of what this step does",
      "tool_name": "<tool name or null>",
      "tool_args": { "<arg>": "<value>" }
    }
  ]
}

Rules:
- Use a tool_name only if one of the available tools is appropriate.
- If no tool fits a step, set tool_name to null — the executor will ask the LLM.
- Keep steps minimal; do not add unnecessary ones.
- Available tools: {tool_names}
"""


def create_plan(
    task: str,
    provider: str = "openai",
    model: str | None = None,
    api_key: str | None = None,
) -> Plan:
    """Ask the LLM to decompose *task* into an ordered list of Steps."""
    tool_names = ", ".join(registry.names) if registry.names else "none"
    system_prompt = _PLAN_SYSTEM.format(tool_names=tool_names)

    if provider == "openai":
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task},
        ]
        kwargs: dict[str, Any] = {"response_format": {"type": "json_object"}}
    elif provider == "anthropic":
        messages = [{"role": "user", "content": task}]
        kwargs = {"system": system_prompt}
    elif provider == "gemini":
        messages = [{"role": "user", "parts": [{"text": f"{system_prompt}\n\nTask: {task}"}]}]
        kwargs = {}
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    call_kwargs: dict[str, Any] = {**kwargs}
    if model:
        call_kwargs["model"] = model
    if api_key:
        call_kwargs["api_key"] = api_key

    response = call_llm(provider, messages, **call_kwargs)

    raw_text = response["content"]
    # Strip markdown code fences if the model added them anyway
    raw_text = raw_text.strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    data = json.loads(raw_text)
    steps = [Step(**s) for s in data.get("steps", [])]
    return Plan(task=task, steps=steps)


# ---------------------------------------------------------------------------
# Step 2 — execute plan
# ---------------------------------------------------------------------------

def execute_plan(
    plan: Plan,
    provider: str = "openai",
    model: str | None = None,
    api_key: str | None = None,
) -> Plan:
    """
    Run every step in *plan* in order.
    - Tool steps  : call execute_tool() directly.
    - Reason steps: call the LLM with accumulated context.
    """
    context_lines: list[str] = [f"Task: {plan.task}"]

    for step in plan.steps:
        print(f"[step {step.number}] {step.description}")
        try:
            if step.tool_name and step.tool_name in registry:
                # --- tool call ---
                raw = execute_tool(step.tool_name, step.tool_args)
                step.result = str(raw)
            else:
                # --- LLM reasoning step ---
                context = "\n".join(context_lines)
                prompt = (
                    f"{context}\n\n"
                    f"Now do step {step.number}: {step.description}\n"
                    "Provide a concise answer."
                )
                if provider == "openai":
                    messages = [{"role": "user", "content": prompt}]
                    kwargs: dict[str, Any] = {}
                elif provider == "anthropic":
                    messages = [{"role": "user", "content": prompt}]
                    kwargs = {}
                elif provider == "gemini":
                    messages = [{"role": "user", "parts": [{"text": prompt}]}]
                    kwargs = {}
                else:
                    raise ValueError(f"Unsupported provider: {provider}")

                if model:
                    kwargs["model"] = model
                if api_key:
                    kwargs["api_key"] = api_key

                resp = call_llm(provider, messages, **kwargs)
                step.result = resp["content"]

            step.status = "done"
        except Exception as exc:
            step.result = f"Error: {exc}"
            step.status = "failed"

        context_lines.append(
            f"Step {step.number} ({step.description}): {step.result}"
        )
        print(f"         -> {step.result}")

    return plan


# ---------------------------------------------------------------------------
# Step 3 — synthesize final answer
# ---------------------------------------------------------------------------

_FINISH_SYSTEM = (
    "You are a helpful assistant. "
    "Given a task and the results of each step, write a clear, concise final answer."
)


def finish(
    plan: Plan,
    provider: str = "openai",
    model: str | None = None,
    api_key: str | None = None,
) -> str:
    """Ask the LLM to summarise all step results into one final answer."""
    step_summary = "\n".join(
        f"Step {s.number} — {s.description}: {s.result}" for s in plan.steps
    )
    user_msg = f"Task: {plan.task}\n\nStep results:\n{step_summary}\n\nFinal answer:"

    if provider == "openai":
        messages = [
            {"role": "system", "content": _FINISH_SYSTEM},
            {"role": "user", "content": user_msg},
        ]
        kwargs: dict[str, Any] = {}
    elif provider == "anthropic":
        messages = [{"role": "user", "content": user_msg}]
        kwargs = {"system": _FINISH_SYSTEM}
    elif provider == "gemini":
        messages = [{"role": "user", "parts": [{"text": f"{_FINISH_SYSTEM}\n\n{user_msg}"}]}]
        kwargs = {}
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    if model:
        kwargs["model"] = model
    if api_key:
        kwargs["api_key"] = api_key

    resp = call_llm(provider, messages, **kwargs)
    return resp["content"]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_task(
    task: str,
    provider: str = "openai",
    model: str | None = None,
    api_key: str | None = None,
) -> str:
    """
    Full Plan-and-Execute pipeline.

    Parameters
    ----------
    task     : natural-language task description
    provider : "openai" | "anthropic" | "gemini"
    model    : optional model override
    api_key  : optional API key override (falls back to env var)

    Returns
    -------
    Final answer string.
    """
    print(f"\n=== TASK ===\n{task}\n")

    print("=== PLANNING ===")
    plan = create_plan(task, provider=provider, model=model, api_key=api_key)
    for s in plan.steps:
        tool_info = f" [tool: {s.tool_name}]" if s.tool_name else " [reason]"
        print(f"  {s.number}. {s.description}{tool_info}")

    print("\n=== EXECUTING ===")
    plan = execute_plan(plan, provider=provider, model=model, api_key=api_key)

    print("\n=== FINAL ANSWER ===")
    answer = finish(plan, provider=provider, model=model, api_key=api_key)
    plan.final_answer = answer
    print(answer)

    return answer
