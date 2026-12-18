"""Serve both UIs from one process (Cloud Run exposes a single port).

    /          -> main UI (upload / documents / chat), password-protected
    /student   -> student UI (chat + MCQ practice, no document management)

The admin UI requires a login when ADMIN_PASSWORD is set (username from
ADMIN_USERNAME, default "admin"). The student UI is always open.

Run: uvicorn ui.combined_app:app --host 0.0.0.0 --port $PORT
"""

import logging
import os

import gradio as gr
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from ui.gradio_app import demo as main_demo
from ui.student_app import demo as student_demo

load_dotenv()

_ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
_ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")

if _ADMIN_PASSWORD:
    _admin_auth = (_ADMIN_USERNAME, _ADMIN_PASSWORD)
else:
    _admin_auth = None
    logging.warning("ADMIN_PASSWORD is not set — the admin UI at / is unprotected.")

app = FastAPI()


@app.get("/student", include_in_schema=False)
def _student_redirect():
    # Without this, "/student" (no trailing slash) falls through to the "/"
    # mount and returns 404.
    return RedirectResponse(url="/student/")


app = gr.mount_gradio_app(app, student_demo, path="/student")
app = gr.mount_gradio_app(app, main_demo, path="/", auth=_admin_auth)
