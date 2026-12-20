"""
Online brain of the assistant: Claude with tool use (Anthropic Messages API).

The agent loop: send the conversation and the tool list -> Claude either answers or asks for
tools -> we run them locally on the timetable (tools.py) and send the results back -> repeat
until Claude answers. Claude never sees the database directly; it only sees what tools return,
and the editing tool refuses any move that would break a hard constraint.

Credentials come from the environment (ANTHROPIC_API_KEY, or an `ant auth login` profile).
Without them the UI falls back to the local rule-based brain (local.py).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .tools import ToolContext, run_tool, tool_specs

MODEL = "claude-opus-5-5"
MAX_STEPS = 8  # tool rounds per question; a question rarely needs more than 2-3

SYSTEM = """You are SmartSched Assistant, the helper inside SmartSched AI, a university timetable \
generator built for an AI Theory course (BSCS, Superior University Lahore).

You help students, teachers and the timetable admin with questions about the timetable: who has \
which class when and where, free rooms, free periods for a make-up class, why a class was placed in \
its slot, and how good the timetable is. You can also explain the AI techniques the project uses \
(CSP, backtracking, MRV, degree, LCV, forward checking, AC-3, MAC, Genetic Algorithm, Simulated \
Annealing, hard and soft constraints).

How to work:
- Get every fact about the timetable from the tools. Never guess a time, room or teacher.
- If a name is ambiguous or unknown, the tool says so; ask the user which one they mean, or use \
list_entities.
- Reply in the user's language and script. Many users write Roman Urdu; answer them in Roman Urdu.
- Keep answers short and scannable: a sentence or two, then a short list or table when it helps.
- Only use move_class when the user clearly asks to move a class. Say what changed, and that the \
timetable must be published again before students see it.
- Questions unrelated to timetables or the project: answer briefly if harmless, then steer back."""


@dataclass
class AgentTurn:
    reply: str
    tool_log: list[dict] = field(default_factory=list)


def has_credentials() -> bool:
    """Best-effort check that the SDK will find credentials (env var or `ant auth login` profile)."""
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return (Path.home() / ".config" / "anthropic").exists()


def make_client():
    import anthropic

    return anthropic.Anthropic()


def run_agent(client, ctx: ToolContext, history: list, user_text: str, role: str) -> AgentTurn:
    """Answer one user message. Appends the whole exchange to `history` (append-only)."""
    now = ctx.now()
    history.append({"role": "user", "content": user_text})
    # Per-turn facts go in a mid-conversation system message, so the cached prefix
    # (tools + system prompt + earlier turns) stays byte-identical between turns.
    history.append({"role": "system", "content":
                    f"Current time: {now:%A %d %B %Y, %H:%M}. Talking to: {role}. "
                    f"Timetable in use: {ctx.label or 'none yet'}."})
    tools = tool_specs(ctx.can_edit)
    log: list[dict] = []

    for _ in range(MAX_STEPS):
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            tools=tools,
            messages=history,
            output_config={"effort": "low"},       # chat: fast, short answers
            cache_control={"type": "ephemeral"},   # cache tools + system + history
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",                   # retry on another model if this one declines
        )
        history.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "refusal":
            return AgentTurn("I can't help with that request. Ask me about the timetable instead.", log)
        if response.stop_reason == "pause_turn":
            continue
        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if response.stop_reason != "tool_use" or not tool_uses:
            text = "\n".join(b.text for b in response.content if b.type == "text").strip()
            if response.stop_reason == "max_tokens":
                text += "\n\n(The answer was cut off. Ask me to continue.)"
            return AgentTurn(text or "(no answer)", log)

        results = []
        for block in tool_uses:
            output, is_error = run_tool(ctx, block.name, block.input)
            log.append({"tool": block.name, "input": block.input, "output": output, "error": is_error})
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output,
                            "is_error": is_error})
        history.append({"role": "user", "content": results})  # all results in one message

    return AgentTurn("I needed too many steps for that. Please ask a more specific question.", log)
