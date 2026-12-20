"""
Assistant: chat with SmartSched in English or Roman Urdu.

Two brains share one set of timetable tools (smartsched/assistant/tools.py):
  * Claude (online) - a tool-using LLM agent, when Anthropic credentials are available.
  * Local mode (offline) - a rule-based agent, always available.
Students (read-only link) chat about the published timetable; the admin chats about the current
one and may also ask the assistant to suggest or make clash-free moves.
"""
import copy

import streamlit as st

from smartsched.assistant import ToolContext, has_credentials, local_answer, make_client, run_agent
from smartsched.loader import load_published
from smartsched.ui import PUBLISHED_PATH, is_student_mode, page_header, setup_page, student_setup

student = is_student_mode()
if student:
    student_setup("Ask SmartSched")
    st.query_params["view"] = "student"
else:
    setup_page("Assistant")
ss = st.session_state

# ---- What the assistant can see ----
if student:
    pub = load_published(PUBLISHED_PATH)
    problem, tt, label = (pub[0], pub[1], pub[2]["label"]) if pub else (None, None, "")
    role = "a student or teacher (read-only)"
else:
    problem, label = ss.problem, ss.final_label or ""
    tt = copy.copy(ss.final_tt) if ss.final_tt is not None else None
    role = "the timetable admin"

page_header("Ask SmartSched",
            "Ask about classes, rooms, free periods or why a class sits where it does. English or Roman Urdu.")

key = "student" if student else "admin"
chat = ss.setdefault(f"chat_{key}", [])          # what the page shows
history = ss.setdefault(f"llm_{key}", [])        # what Claude sees (append-only)

try:
    import anthropic  # noqa: F401
    sdk = True
except ImportError:
    sdk = False

top = st.columns([3, 1.3])
use_claude = top[1].toggle("Use Claude", value=sdk and has_credentials(), disabled=not sdk, key=f"use_claude_{key}",
                           help="On: Claude answers and chooses the tools itself. Off: the offline rule-based "
                                "assistant answers. Both use the same timetable tools.")
with top[0]:
    if problem is None:
        st.info("The timetable has not been published yet, so I can only explain how SmartSched works.")
    elif tt is None:
        st.info("No timetable yet. Generate one first; until then I can explain the AI techniques.")
    else:
        st.caption(f"Answering from: **{label}**. "
                   + ("Brain: Claude (online), tool use." if use_claude else "Brain: local rules (offline)."))

SUGGESTIONS = ["BSCS-6C ki aaj ki classes?", "Next class of Sheikh", "Free rooms on Monday period 3",
               "Why is CS-351 on its slot?", "MRV kya hai?"]
if not student:
    SUGGESTIONS[-1] = "How many clashes and what is the penalty?"
picked = st.pills("Try asking", SUGGESTIONS, key=f"pills_{key}", label_visibility="collapsed")

for msg in chat:
    with st.chat_message(msg["role"], avatar=":material/person:" if msg["role"] == "user" else ":material/smart_toy:"):
        st.markdown(msg["content"])
        if msg.get("tools"):
            with st.expander(f"Agent steps: {len(msg['tools'])} tool call(s), {msg['brain']}"):
                for t in msg["tools"]:
                    st.markdown(f"**{t['tool']}** `{t['input']}`" + ("  :red[error]" if t["error"] else ""))
                    st.code(t["output"], language=None)

prompt = st.chat_input("Ask about the timetable…")
if picked and ss.get(f"last_pick_{key}") != picked:
    ss[f"last_pick_{key}"] = picked
    prompt = prompt or picked

if prompt:
    chat.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)

    ctx = ToolContext(problem, tt, label, None if student else ss.csp_result, can_edit=not student) \
        if problem is not None else None
    reply, tools, brain, note = "", [], "local rules", ""
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        with st.spinner("Thinking…"):
            if use_claude and ctx is not None:
                mark = len(history)
                try:
                    turn = run_agent(make_client(), ctx, history, prompt, role)
                    reply, tools, brain = turn.reply, turn.tool_log, "Claude"
                except Exception as e:  # no credentials, network, rate limit...: answer offline instead
                    del history[mark:]  # keep Claude's history valid for the next question
                    note = f"Claude is not available ({type(e).__name__}), so the offline assistant answered."
            if not reply:
                if ctx is None:
                    from smartsched.assistant.local import CONCEPTS, HELP
                    low = f" {prompt.lower()} "
                    reply = next((v for k, v in CONCEPTS.items() if any(w in low for w in k)), HELP)
                else:
                    reply, tools = local_answer(ctx, prompt)
                reply = reply.replace("\n", "  \n")  # plain-text lines -> markdown line breaks
        st.markdown(reply)
        if note:
            st.caption(note)

    chat.append({"role": "assistant", "content": reply + (f"\n\n*{note}*" if note else ""), "tools": tools,
                 "brain": brain})
    if ctx is not None and ctx.changed and not student:
        ss.final_tt = ctx.tt
        ss.final_label = (ss.final_label or "Timetable").removesuffix(" (edited)") + " (edited)"
        st.toast("Timetable updated. Publish it again from Timetable View so students see the change.")
    st.rerun()

if chat and st.button("Clear conversation", icon=":material/delete_sweep:"):
    chat.clear()
    history.clear()
    st.rerun()

with st.expander("How this assistant works"):
    st.markdown(
        "- **Tools:** schedule lookup, next class, free rooms, common free periods, explain a placement, "
        "timetable summary" + ("; for the admin also *suggest moves* and *move a class*." if not student else ".")
        + "\n- **Claude (online):** reads your question, decides which tools to call, reads their results and "
        "writes the answer. It never sees the data directly, only what the tools return.\n"
        "- **Local mode (offline):** matches keywords (English or Roman Urdu) to the same tools. No internet needed.\n"
        "- **Safety:** moving a class re-checks every hard constraint first, so the assistant cannot create a clash.")
