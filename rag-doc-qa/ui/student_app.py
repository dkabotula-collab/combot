"""Student-facing UI: account login/registration, per-account chat history,
token allowance, chat, and MCQ practice.

Same FastAPI backend as ui/gradio_app.py, but stripped down for students: no
document upload/select/delete and no retrieved-chunk panels. Every API call
carries the student's bearer token, so history and usage are per account.
"""

import json
import os
import re
import time
from collections.abc import Generator
from datetime import datetime, timezone

import httpx
import gradio as gr

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000")

# Unlimited read timeout for SSE streams; short connect timeout.
_STREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=None, write=None, pool=None)

# Gemini's streaming API can return the answer as just a handful of large
# chunks (a whole paragraph at once) rather than one small piece per token,
# which makes the chat look like it renders all at once even though it's
# technically SSE. Re-reveal each chunk word-by-word on the client with a
# small delay so the UI always feels like a smooth stream regardless of how
# chunky the upstream SSE events are.
_TYPEWRITER_DELAY_SECONDS = 0.02
# Leading whitespace is part of the token: Gemini chunks often start with a
# space, and dropping it glues words together at chunk boundaries.
_WORD_SPLIT_RE = re.compile(r"\s*\S+\s*|\s+")

# The login token is kept in the browser (localStorage) so a page refresh
# doesn't log the student out. The backend validates it on every request, so
# a tampered value simply fails authentication.
_BROWSER_STATE_SECRET = (
    os.getenv("BROWSER_STATE_SECRET") or os.getenv("ADMIN_PASSWORD") or "student-local-secret"
)


# ── API helpers ────────────────────────────────────────────────────────────────

def _headers(auth: dict | None) -> dict:
    return {"Authorization": f"Bearer {(auth or {}).get('token', '')}"}


def _detail(e: httpx.HTTPStatusError) -> str:
    try:
        return e.response.json().get("detail", str(e))
    except Exception:
        return e.response.text or str(e)


def fetch_sessions(auth) -> list[tuple[str, str]]:
    """Return list of (display_label, session_id) tuples, newest first."""
    try:
        resp = httpx.get(f"{BASE_URL}/user/sessions", headers=_headers(auth), timeout=10)
        resp.raise_for_status()
        sessions = resp.json().get("sessions", [])
        return [(f"{s['name']}  ({s['message_count']} msg)", s["id"]) for s in sessions]
    except Exception:
        return []


def api_create_session(auth) -> dict:
    resp = httpx.post(f"{BASE_URL}/user/sessions", json={}, headers=_headers(auth), timeout=10)
    resp.raise_for_status()
    return resp.json()


def api_get_session(auth, session_id: str) -> dict:
    resp = httpx.get(f"{BASE_URL}/user/sessions/{session_id}", headers=_headers(auth), timeout=10)
    resp.raise_for_status()
    return resp.json()


def api_rename_session(auth, session_id: str, name: str) -> None:
    httpx.patch(
        f"{BASE_URL}/user/sessions/{session_id}", json={"name": name},
        headers=_headers(auth), timeout=10,
    )


def api_delete_session(auth, session_id: str) -> None:
    httpx.delete(f"{BASE_URL}/user/sessions/{session_id}", headers=_headers(auth), timeout=10)


def fetch_me(auth) -> dict | None:
    if not (auth or {}).get("token"):
        return None
    try:
        resp = httpx.get(f"{BASE_URL}/auth/me", headers=_headers(auth), timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def _account_text(me: dict | None) -> str:
    if not me:
        return ""
    try:
        resets_in = datetime.fromisoformat(me["resets_at"]) - datetime.now(timezone.utc)
        hours, minutes = divmod(max(0, int(resets_in.total_seconds())) // 60, 60)
        resets = f" — resets in {hours}h {minutes}m"
    except Exception:
        resets = ""
    return (
        f"**{me['username']}** — tokens used: **{me['tokens_used']:,} / {me['token_limit']:,}** "
        f"({me['tokens_remaining']:,} left){resets}"
    )


# ── Account handlers ───────────────────────────────────────────────────────────
# Outputs: auth, login_col, app_col, account_md, sessions_radio, login_status,
#          chatbot, current_session_id

def _logged_in(token: str):
    auth = {"token": token}
    me = fetch_me(auth)
    return (
        auth,
        gr.update(visible=False),
        gr.update(visible=True),
        _account_text(me),
        gr.update(choices=fetch_sessions(auth), value=None),
        "",
        [],
        None,
    )


def _logged_out(message: str = ""):
    return (
        {},
        gr.update(visible=True),
        gr.update(visible=False),
        "",
        gr.update(choices=[], value=None),
        message,
        [],
        None,
    )


def _auth_call(path: str, username: str, password: str):
    try:
        resp = httpx.post(
            f"{BASE_URL}{path}", json={"username": username or "", "password": password or ""},
            timeout=20,
        )
        resp.raise_for_status()
        return _logged_in(resp.json()["token"])
    except httpx.HTTPStatusError as e:
        return _logged_out(f"⚠️ {_detail(e)}")
    except Exception as e:
        return _logged_out(f"⚠️ Request failed: {e}")


def do_login(username, password):
    return _auth_call("/auth/login", username, password)


def do_register(username, password, confirm):
    if password != confirm:
        return _logged_out("⚠️ Passwords don't match.")
    return _auth_call("/auth/register", username, password)


def do_logout(auth):
    try:
        httpx.post(f"{BASE_URL}/auth/logout", headers=_headers(auth), timeout=10)
    except Exception:
        pass
    return _logged_out("You have been logged out.")


def restore_login(auth):
    """Runs on page load: resume the session if the stored token is still valid."""
    if (auth or {}).get("token") and fetch_me(auth):
        return _logged_in(auth["token"])
    return _logged_out("")


def refresh_account(auth):
    return _account_text(fetch_me(auth))


# ── Chat session handlers ──────────────────────────────────────────────────────

def new_chat(auth):
    """Create a new session, clear the chat, and refresh the session list."""
    try:
        session_id = api_create_session(auth)["id"]
    except Exception as e:
        return [], gr.update(), None, f"Failed to create session: {e}", ""
    return [], gr.update(choices=fetch_sessions(auth), value=session_id), session_id, "", ""


def switch_session(auth, session_id):
    """Load the selected session's history into the chatbot."""
    if not session_id:
        return [], None, ""
    try:
        session = api_get_session(auth, session_id)
        history = [{"role": m["role"], "content": m["content"]} for m in session["messages"]]
        name = session.get("name", "")
    except Exception:
        history, name = [], ""
    return history, session_id, name


def rename_session(auth, session_id, new_name):
    if not session_id or not new_name.strip():
        update = gr.update()
        return update, update
    try:
        api_rename_session(auth, session_id, new_name.strip())
    except Exception:
        pass
    update = gr.update(choices=fetch_sessions(auth), value=session_id)
    return update, update


def delete_session(auth, session_id):
    if not session_id:
        return [], gr.update(choices=[], value=None), None, ""
    try:
        api_delete_session(auth, session_id)
    except Exception:
        pass
    choices = fetch_sessions(auth)
    first_id = choices[0][1] if choices else None
    history, name = [], ""
    if first_id:
        try:
            session = api_get_session(auth, first_id)
            history = [{"role": m["role"], "content": m["content"]} for m in session["messages"]]
            name = session.get("name", "")
        except Exception:
            pass
    return history, gr.update(choices=choices, value=first_id), first_id, name


def ask_question(question, search_web, session_id, chat_history, auth) -> Generator:
    if not question.strip():
        notice = "⚠️ Please enter a question."
        yield chat_history + [{"role": "assistant", "content": notice}], gr.update()
        return

    active_session_id = session_id
    if not active_session_id:
        try:
            active_session_id = api_create_session(auth)["id"]
        except Exception:
            active_session_id = None

    # Immediately show user message + thinking indicator so the browser
    # has something to render while the cloud model starts responding.
    pending = chat_history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": "▌"},
    ]
    yield pending, gr.update()

    current_answer = ""

    try:
        with httpx.stream(
            "POST",
            f"{BASE_URL}/user/chat",
            json={
                "question": question,
                "search_web": search_web,
                "session_id": active_session_id,
            },
            headers=_headers(auth),
            timeout=_STREAM_TIMEOUT,
        ) as resp:
            if resp.status_code != 200:
                resp.read()
                try:
                    detail = resp.json().get("detail", resp.text)
                except Exception:
                    detail = resp.text
                raise RuntimeError(detail)

            for line in resp.iter_lines():
                if not line.startswith("data: "):
                    continue
                try:
                    event = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue

                etype = event.get("type")
                if etype == "token":
                    piece = event.get("content", "")
                    words = _WORD_SPLIT_RE.findall(piece) or [piece]
                    for i, word in enumerate(words):
                        if not word:
                            continue
                        current_answer += word
                        # Re-rendering the whole markdown on every word makes the
                        # browser crawl on long answers, so update in small batches.
                        if (i + 1) % 6 and i != len(words) - 1:
                            continue
                        updated = chat_history + [
                            {"role": "user", "content": question},
                            {"role": "assistant", "content": current_answer + "▌"},
                        ]
                        yield updated, gr.update()
                        time.sleep(_TYPEWRITER_DELAY_SECONDS)
                elif etype == "clear":
                    current_answer = ""
                elif etype == "done":
                    current_answer += event.get("lectures_md") or ""
                    links = [
                        f"- [{s.get('title') or s['href']}]({s['href']})"
                        for s in (event.get("web_sources") or [])
                        if s.get("href")
                    ]
                    if links:
                        current_answer += "\n\n**Web sources:**\n" + "\n".join(links)
                    break
                elif etype == "error":
                    current_answer = f"Error: {event.get('content', 'Unknown error')}"
                    break

    except Exception as exc:
        current_answer = f"⚠️ {exc}"

    final_history = chat_history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": current_answer or "(no response)"},
    ]
    yield final_history, gr.update(
        choices=fetch_sessions(auth), value=active_session_id
    )


# ── MCQ practice ───────────────────────────────────────────────────────────────

_MCQ_TASKS = [
    "diagnosis",
    "next best step in management",
    "mechanism of action",
    "pharmacology / adverse effects",
    "pathophysiology",
    "interpretation of labs / imaging",
]

_EMPTY_QUIZ = {"questions": [], "idx": 0, "score": 0, "answered": False}


def _md(text: str) -> str:
    """Keep single newlines (e.g. lab lists) as line breaks in markdown."""
    return (text or "").replace("\n", "  \n")


def _render_question(state: dict):
    """Outputs: quiz_state, progress, question, options, submit_btn, next_btn, feedback."""
    q = state["questions"][state["idx"]]
    total = len(state["questions"])
    choices = [(f"{label}. {text}", label) for label, text in q["options"].items()]
    return (
        state,
        f"**Question {state['idx'] + 1} of {total}** — Score: {state['score']}/{state['idx']}",
        f"{_md(q['stem'])}\n\n**{q['lead_in']}**",
        gr.update(choices=choices, value=None, interactive=True),
        gr.update(interactive=True),
        gr.update(interactive=False),
        "",
    )


def _quiz_message(message: str, state: dict | None = None):
    return (
        state or _EMPTY_QUIZ,
        message,
        "",
        gr.update(choices=[], value=None, interactive=False),
        gr.update(interactive=False),
        gr.update(interactive=False),
        "",
    )


def start_quiz(topic, n, difficulty, task, auth):
    if not (topic or "").strip():
        yield _quiz_message("⚠️ Enter a topic first.")
        return

    yield _quiz_message("⏳ Generating questions from the course materials…")
    try:
        resp = httpx.post(
            f"{BASE_URL}/user/mcq/generate",
            json={"topic": topic, "n": int(n), "difficulty": difficulty, "task": task},
            headers=_headers(auth),
            timeout=300,
        )
        resp.raise_for_status()
        questions = resp.json().get("questions", [])
    except httpx.HTTPStatusError as e:
        yield _quiz_message(f"⚠️ {_detail(e)}")
        return
    except Exception as e:
        yield _quiz_message(f"⚠️ Request failed: {e}")
        return

    if not questions:
        yield _quiz_message("⚠️ No questions were generated. Try a different topic.")
        return

    state = {
        "questions": questions, "idx": 0, "score": 0, "answered": False,
        "answers": [],
        "meta": {"topic": topic.strip(), "difficulty": difficulty, "task": task},
    }
    yield _render_question(state)


def submit_answer(choice, state):
    if not state["questions"] or state["answered"]:
        return state, gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    if not choice:
        return (
            state, gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            "⚠️ Select an answer first.",
        )

    q = state["questions"][state["idx"]]
    correct = q["correct"]
    is_right = choice == correct
    state = {
        **state,
        "answered": True,
        "score": state["score"] + int(is_right),
        "answers": [*state.get("answers", []), choice],
    }

    verdict = "✅ **Correct!**" if is_right else f"❌ **Incorrect.** You chose {choice}."
    feedback = (
        f"{verdict}\n\n**Correct answer: {correct}. {q['options'][correct]}**\n\n"
        f"{_md(q['explanation'])}"
    )
    is_last = state["idx"] == len(state["questions"]) - 1
    return (
        state,
        f"**Question {state['idx'] + 1} of {len(state['questions'])}** — "
        f"Score: {state['score']}/{state['idx'] + 1}",
        gr.update(),
        gr.update(interactive=False),
        gr.update(interactive=False),
        gr.update(interactive=True, value="Finish" if is_last else "Next Question"),
        feedback,
    )


def _save_quiz(state: dict, auth) -> bool:
    """Store the finished quiz so the student can review it later."""
    meta = state.get("meta") or {}
    try:
        resp = httpx.post(
            f"{BASE_URL}/user/quizzes",
            json={
                "topic": meta.get("topic", ""),
                "difficulty": meta.get("difficulty", ""),
                "task": meta.get("task", ""),
                "questions": state["questions"],
                "answers": state.get("answers", []),
            },
            headers=_headers(auth),
            timeout=15,
        )
        resp.raise_for_status()
        return True
    except Exception:
        return False


def next_question(state, auth):
    if not state["questions"]:
        return _quiz_message("")

    total = len(state["questions"])
    if state["idx"] >= total - 1:
        pct = round(100 * state["score"] / total)
        saved = _save_quiz(state, auth)
        note = (
            "This quiz was saved under **My quiz history** below."
            if saved
            else "⚠️ This quiz could not be saved to your history."
        )
        return _quiz_message(
            f"### Quiz complete\n\nYou scored **{state['score']} / {total}** ({pct}%).\n\n"
            f"{note}\n\nGenerate a new set above to keep practicing.",
            _EMPTY_QUIZ,
        )

    state = {**state, "idx": state["idx"] + 1, "answered": False}
    return _render_question(state)


def _local_time(iso: str) -> str:
    try:
        dt = datetime.fromisoformat(iso).astimezone()
        return dt.strftime("%b %d, %I:%M %p")
    except Exception:
        return iso


def refresh_quiz_history(auth):
    """Fill the history dropdown with the student's past quizzes, newest first."""
    try:
        resp = httpx.get(f"{BASE_URL}/user/quizzes", headers=_headers(auth), timeout=10)
        resp.raise_for_status()
        quizzes = resp.json().get("quizzes", [])
    except Exception:
        quizzes = []
    choices = [
        (f"{_local_time(q['created_at'])} — {q['topic']} — {q['score']}/{q['total']}", q["id"])
        for q in quizzes
    ]
    return gr.update(choices=choices, value=choices[0][1] if choices else None)


def show_quiz_review(auth, quiz_id, missed_only):
    """Render a past quiz: each question with your answer, the key, and the explanation."""
    if not quiz_id:
        return "No saved quizzes yet. Finish a quiz and it will appear here."
    try:
        resp = httpx.get(f"{BASE_URL}/user/quizzes/{quiz_id}", headers=_headers(auth), timeout=10)
        resp.raise_for_status()
        quiz = resp.json()
    except Exception as e:
        return f"⚠️ Could not load this quiz: {e}"

    questions, answers = quiz["questions"], quiz["answers"]
    parts = [
        f"### {quiz['topic']}\n"
        f"{quiz['difficulty'].capitalize()} · {quiz['task']} · "
        f"**Score {quiz['score']}/{quiz['total']}** · {_local_time(quiz['created_at'])}"
    ]
    shown = 0
    for i, q in enumerate(questions):
        chosen = answers[i] if i < len(answers) else None
        right = chosen == q["correct"]
        if missed_only and right:
            continue
        shown += 1
        options = "\n".join(
            f"- {'**' if label == q['correct'] else ''}{label}. {text}"
            f"{'** ✅' if label == q['correct'] else ''}"
            f"{' ← your answer' if label == chosen and not right else ''}"
            for label, text in q["options"].items()
        )
        if chosen is None:
            verdict = "⚪ **Not answered**"
        elif right:
            verdict = "✅ **Correct**"
        else:
            verdict = f"❌ **Incorrect** — you chose {chosen}"
        parts.append(
            f"---\n**Question {i + 1}** — {verdict}\n\n{_md(q['stem'])}\n\n"
            f"**{q['lead_in']}**\n\n{options}\n\n**Explanation:** {_md(q['explanation'])}"
        )
    if missed_only and shown == 0:
        parts.append("🎉 You got every question right on this quiz.")
    return "\n\n".join(parts)


# ── Layout ─────────────────────────────────────────────────────────────────────

with gr.Blocks(title="COM BOT") as demo:
    gr.Markdown("## COM BOT")

    auth = gr.BrowserState({}, storage_key="rag_student_auth", secret=_BROWSER_STATE_SECRET)
    current_session_id = gr.State(None)

    # ── Login / register ──────────────────────────────────────────────────────
    with gr.Column(visible=True) as login_col:
        with gr.Tabs():
            with gr.Tab("Log in"):
                login_user = gr.Textbox(label="Username")
                login_pass = gr.Textbox(label="Password", type="password")
                login_btn = gr.Button("Log in", variant="primary")
            with gr.Tab("Create account"):
                reg_user = gr.Textbox(
                    label="Username", info="3-32 characters: letters, digits, _ . -"
                )
                reg_pass = gr.Textbox(label="Password", type="password", info="At least 8 characters")
                reg_confirm = gr.Textbox(label="Confirm password", type="password")
                reg_btn = gr.Button("Create account", variant="primary")
        login_status = gr.Markdown("")

    # ── Main app (shown after login) ──────────────────────────────────────────
    with gr.Column(visible=False) as app_col:
        with gr.Row():
            account_md = gr.Markdown("")
            logout_btn = gr.Button("Log out", size="sm", scale=0)

        with gr.Tabs():
            with gr.Tab("Chat"):
                with gr.Row():
                    # ── Left sidebar ──────────────────────────────────────────
                    with gr.Column(scale=1):
                        web_search_toggle = gr.Checkbox(
                            label="Search internet if not found in documents",
                            value=False,
                        )

                        gr.Markdown("---")
                        gr.Markdown("### Chat Sessions")
                        new_chat_btn = gr.Button("+ New Chat", variant="primary")
                        sessions_radio = gr.Radio(
                            label="",
                            choices=[],
                            value=None,
                            interactive=True,
                        )
                        with gr.Row():
                            rename_box = gr.Textbox(
                                label="Rename session",
                                placeholder="New name…",
                                scale=3,
                                show_label=False,
                            )
                            rename_btn = gr.Button("Rename", scale=1)
                            delete_btn = gr.Button("Delete", scale=1, variant="stop")

                    # ── Main chat area ────────────────────────────────────────
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(label="Chat", height=550)
                        question_box = gr.Textbox(
                            label="Your Question",
                            placeholder="Ask something about the course materials…",
                        )
                        ask_btn = gr.Button("Ask", variant="primary")

            with gr.Tab("MCQ Practice") as mcq_tab:
                quiz_state = gr.State(_EMPTY_QUIZ)
                with gr.Row():
                    mcq_topic = gr.Textbox(
                        label="Topic",
                        placeholder="e.g. adrenal cortical disorders",
                        scale=3,
                    )
                    mcq_count = gr.Slider(
                        label="Questions", minimum=1, maximum=10, step=1, value=5, scale=1
                    )
                with gr.Row():
                    mcq_difficulty = gr.Dropdown(
                        label="Difficulty", choices=["easy", "medium", "hard"], value="medium"
                    )
                    mcq_task = gr.Dropdown(
                        label="Task type", choices=_MCQ_TASKS, value=_MCQ_TASKS[0]
                    )
                mcq_generate_btn = gr.Button("Generate Practice Questions", variant="primary")

                mcq_progress = gr.Markdown("")
                mcq_question = gr.Markdown("")
                mcq_options = gr.Radio(
                    label="Select one answer", choices=[], value=None, interactive=False
                )
                with gr.Row():
                    mcq_submit_btn = gr.Button("Submit Answer", variant="primary", interactive=False)
                    mcq_next_btn = gr.Button("Next Question", interactive=False)
                mcq_feedback = gr.Markdown("")

                gr.Markdown("---")
                with gr.Accordion("My quiz history (review questions you missed)", open=False):
                    with gr.Row():
                        history_dropdown = gr.Dropdown(
                            label="Past quizzes", choices=[], value=None, scale=4
                        )
                        history_refresh_btn = gr.Button("Refresh", scale=1)
                    history_missed_only = gr.Checkbox(
                        label="Show only the questions I got wrong", value=False
                    )
                    history_md = gr.Markdown("")

    # ── Wiring ────────────────────────────────────────────────────────────────

    _account_outputs = [
        auth, login_col, app_col, account_md, sessions_radio, login_status,
        chatbot, current_session_id,
    ]

    demo.load(fn=restore_login, inputs=[auth], outputs=_account_outputs)

    login_btn.click(fn=do_login, inputs=[login_user, login_pass], outputs=_account_outputs)
    login_pass.submit(fn=do_login, inputs=[login_user, login_pass], outputs=_account_outputs)
    reg_btn.click(
        fn=do_register, inputs=[reg_user, reg_pass, reg_confirm], outputs=_account_outputs
    )
    logout_btn.click(fn=do_logout, inputs=[auth], outputs=_account_outputs)

    new_chat_btn.click(
        fn=new_chat,
        inputs=[auth],
        outputs=[chatbot, sessions_radio, current_session_id, rename_box, question_box],
    )

    sessions_radio.change(
        fn=switch_session,
        inputs=[auth, sessions_radio],
        outputs=[chatbot, current_session_id, rename_box],
    )

    rename_btn.click(
        fn=rename_session,
        inputs=[auth, current_session_id, rename_box],
        outputs=[sessions_radio, sessions_radio],
    )

    delete_btn.click(
        fn=delete_session,
        inputs=[auth, current_session_id],
        outputs=[chatbot, sessions_radio, current_session_id, rename_box],
    )

    _ask_inputs = [question_box, web_search_toggle, current_session_id, chatbot, auth]
    _ask_outputs = [chatbot, sessions_radio]

    question_box.submit(fn=ask_question, inputs=_ask_inputs, outputs=_ask_outputs).then(
        fn=refresh_account, inputs=[auth], outputs=[account_md]
    )
    ask_btn.click(fn=ask_question, inputs=_ask_inputs, outputs=_ask_outputs).then(
        fn=refresh_account, inputs=[auth], outputs=[account_md]
    )

    _quiz_outputs = [
        quiz_state, mcq_progress, mcq_question, mcq_options,
        mcq_submit_btn, mcq_next_btn, mcq_feedback,
    ]

    mcq_generate_btn.click(
        fn=start_quiz,
        inputs=[mcq_topic, mcq_count, mcq_difficulty, mcq_task, auth],
        outputs=_quiz_outputs,
    ).then(fn=refresh_account, inputs=[auth], outputs=[account_md])

    mcq_submit_btn.click(
        fn=submit_answer,
        inputs=[mcq_options, quiz_state],
        outputs=_quiz_outputs,
    )

    mcq_next_btn.click(
        fn=next_question,
        inputs=[quiz_state, auth],
        outputs=_quiz_outputs,
    ).then(fn=refresh_quiz_history, inputs=[auth], outputs=[history_dropdown])

    _history_inputs = [auth, history_dropdown, history_missed_only]
    mcq_tab.select(fn=refresh_quiz_history, inputs=[auth], outputs=[history_dropdown])
    history_refresh_btn.click(
        fn=refresh_quiz_history, inputs=[auth], outputs=[history_dropdown]
    )
    history_dropdown.change(fn=show_quiz_review, inputs=_history_inputs, outputs=[history_md])
    history_missed_only.change(fn=show_quiz_review, inputs=_history_inputs, outputs=[history_md])

demo.queue(default_concurrency_limit=10)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("STUDENT_PORT", 7861)))
