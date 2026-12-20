"""The assistant agent: its tools, the offline rule-based brain, and the Claude tool-use loop (with a fake client)."""
from datetime import datetime
from types import SimpleNamespace as NS

import pytest

from smartsched.assistant import ToolContext, local_answer, run_agent, run_tool, tool_specs
from smartsched.assistant.tools import resolve, ToolError
from smartsched.constraints import check_hard

TUE_0830 = datetime(2026, 12, 22, 8, 30)


@pytest.fixture
def ctx(tiny, tiny_valid):
    return ToolContext(tiny, dict(tiny_valid), "test", can_edit=True, now=lambda: TUE_0830)


def test_resolve_names(tiny):
    assert resolve(tiny, "section", "6c") == ("S1", "BSCS-6C")
    assert resolve(tiny, "teacher", "Two")[0] == "T2"
    with pytest.raises(ToolError):
        resolve(tiny, "room", "Room-999")


def test_schedule_and_next_class(ctx):
    text, err = run_tool(ctx, "get_schedule", {"kind": "section", "name": "BSCS-6C", "day": "today"})
    assert not err and "CS-351" in text and "CS-353" in text
    text, _ = run_tool(ctx, "next_class", {"kind": "section", "name": "6C"})
    assert "Happening now" in text and "CS-353" in text.split("Next class:")[1]


def test_free_rooms_excludes_busy(ctx):
    text, err = run_tool(ctx, "find_free_rooms", {"day": "Tue", "period": 2})
    assert not err and "Room-101" not in text and "Room-102" not in text and "Room-103" in text


def test_common_free_slots_respects_unavailability(ctx):
    text, _ = run_tool(ctx, "common_free_slots", {"sections": ["BSCS-6C"], "teachers": ["One"]})
    assert "Mon: P2" in text          # Mon P1 is Dr. One's unavailable slot
    assert "Mon: P1" not in text


def test_move_class_refuses_clash_and_allows_valid_move(ctx):
    # B#1 (BSCS-6C, Ms. Two) onto Tue P1 would clash with A#1 for section BSCS-6C
    text, err = run_tool(ctx, "move_class", {"course_code": "CS-353", "section": "6C", "lecture": 1,
                                             "day": "Tue", "period": 1, "room": "Room-103"})
    assert err and "clash" in text and not ctx.changed
    text, err = run_tool(ctx, "move_class", {"course_code": "CS-353", "section": "6C", "lecture": 1,
                                             "day": "Thu", "period": 2, "room": "Room-103"})
    assert not err and ctx.changed and not check_hard(ctx.problem, ctx.tt)


def test_editing_tools_hidden_from_students(tiny, tiny_valid):
    student = ToolContext(tiny, dict(tiny_valid), can_edit=False)
    names = {t["name"] for t in tool_specs(False)}
    assert "move_class" not in names and "get_schedule" in names
    _, err = run_tool(student, "move_class", {})
    assert err


def test_bad_input_returns_error_text(ctx):
    text, err = run_tool(ctx, "find_free_rooms", {"day": "Funday", "period": 2})
    assert err and "Unknown day" in text


@pytest.mark.parametrize("question, tool", [
    ("BSCS-6C ki aaj ki classes", "get_schedule"),
    ("free rooms on Tuesday period 3", "find_free_rooms"),
    ("why is CS-351 here for 6C", "explain_class"),
    ("how many clashes?", "timetable_summary"),
    ("next class of Two", "next_class"),
])
def test_local_brain_picks_the_right_tool(ctx, question, tool):
    _, log = local_answer(ctx, question)
    assert [entry["tool"] for entry in log] == [tool]


def test_local_brain_explains_concepts(ctx):
    reply, log = local_answer(ctx, "MRV kya hai?")
    assert not log and "minimum remaining values" in reply


class FakeClient:
    """Plays back scripted Messages API responses, recording each request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


def test_claude_agent_loop_runs_tools_and_answers(ctx):
    client = FakeClient([
        NS(stop_reason="tool_use", content=[
            NS(type="text", text="Let me check."),
            NS(type="tool_use", id="tu_1", name="get_schedule", input={"kind": "section", "name": "6C", "day": "Tue"}),
        ]),
        NS(stop_reason="end_turn", content=[NS(type="text", text="BSCS-6C has CS-351 and CS-353 on Tuesday.")]),
    ])
    history = []
    turn = run_agent(client, ctx, history, "6C ki Tuesday ki classes?", "a student")
    assert turn.reply.startswith("BSCS-6C has")
    assert [t["tool"] for t in turn.tool_log] == ["get_schedule"] and not turn.tool_log[0]["error"]
    second = client.requests[1]["messages"]
    assert second[-1]["role"] == "user" and second[-1]["content"][0]["tool_use_id"] == "tu_1"
    assert "CS-351" in second[-1]["content"][0]["content"]
    assert [m["role"] for m in history] == ["user", "system", "assistant", "user", "assistant"]
    assert client.requests[0]["model"] == "claude-opus-5-5"
    assert "move_class" in {t["name"] for t in client.requests[0]["tools"]}  # admin context


def test_claude_refusal_is_handled(ctx):
    client = FakeClient([NS(stop_reason="refusal", content=[])])
    turn = run_agent(client, ctx, [], "something", "a student")
    assert "can't help" in turn.reply
