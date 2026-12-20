"""SmartSched assistant: a chatbot agent with timetable tools (Claude online, rule-based offline)."""
from .local import answer as local_answer
from .llm import AgentTurn, has_credentials, make_client, run_agent
from .tools import TOOLS, ToolContext, run_tool, tool_specs

__all__ = ["AgentTurn", "TOOLS", "ToolContext", "has_credentials", "local_answer", "make_client", "run_agent",
           "run_tool", "tool_specs"]
