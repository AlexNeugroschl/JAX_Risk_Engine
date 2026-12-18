"""
The UI's app: the engine's API (`engine.api.app.create_app`), the portfolio routes (`ui.routes`) and
the page (`ui/static`, at `/ui`; `/` leads there).

    .venv/Scripts/python.exe -m uvicorn ui.app:app
"""
from pathlib import Path

from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from engine.api.app import create_app
from ui.routes import router

#: The page's files.
STATIC = Path(__file__).resolve().parent / "static"


def create_ui_app():
    app = create_app()
    app.include_router(router)
    app.mount("/ui", StaticFiles(directory=STATIC, html=True), name="ui")
    app.add_api_route("/", lambda: RedirectResponse("/ui/"), include_in_schema=False)
    return app


app = create_ui_app()
