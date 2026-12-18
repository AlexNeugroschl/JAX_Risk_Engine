"""
The UI over the API: `ui.app` serves the engine's API (`engine.api`), the portfolio routes
(`ui.routes`: the saved portfolios and the dataset generator's) and the page itself (`ui/static`).

    .venv/Scripts/python.exe -m uvicorn ui.app:app

The page does nothing the API cannot: every action is one of these routes, which any client can call.
`ui` imports the engine and `dataset`; neither imports `ui`.
"""
