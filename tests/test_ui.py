"""
The UI's app (`ui.app`): the engine's API, the portfolio routes (`ui.routes`) and the page.

  * the saved portfolios are the run requests under `JAX_RISK_PORTFOLIOS`'s directories, each
    summarized and served as it is, nothing else served;
  * a generated portfolio is the dataset generator's, its requests the engine admits, saved where
    the list finds it; options the generator refuses are a 400;
  * the page and its scripts are served, `/` leads to it, and the engine's routes are all there.
"""
import gzip
import json

import pytest
from fastapi.testclient import TestClient

from engine.api import routes
from engine.api.requests import RunRequestSchema
from tests.support.runs import run_body


@pytest.fixture
def client(tmp_path, monkeypatch):
    from ui.app import create_ui_app

    library = tmp_path / "library"
    (library / "nested").mkdir(parents=True)
    (library / "swap.json").write_text(json.dumps(run_body(["npv"], ["swap-payer", "european-payer"])))
    (library / "nested" / "book.json.gz").write_bytes(gzip.compress(json.dumps(run_body(["npv"], ["bond"])).encode()))
    (library / "manifest.json").write_text("{}")
    (library / "notes.json").write_text('{"not": "a request"}')
    monkeypatch.setenv("JAX_RISK_PORTFOLIOS", str(library))
    routes.configure_jobs(tmp_path / "jobs.sqlite3", mode="spawn", lock_path=tmp_path / "worker.lock")
    yield TestClient(create_ui_app(), follow_redirects=False)
    routes.shutdown_worker()


def test_the_saved_portfolios_are_the_run_requests_of_the_library(client):
    listed = {p["id"]: p for p in client.get("/portfolios").json()}
    assert set(listed) == {"library/swap.json", "library/nested/book.json.gz"}
    assert listed["library/swap.json"]["by_type"] == {"swap": 1, "european_swaption": 1}
    assert listed["library/swap.json"]["trades"] == 2 and listed["library/swap.json"]["currencies"] == ["USD"]
    body = client.get("/portfolios/library/nested/book.json.gz").json()
    assert [t["trade_type"] for t in body["portfolio"]] == ["bond"]
    assert client.get("/portfolios/library/../secret.json").status_code == 404
    assert client.get("/portfolios/library/manifest.json").status_code == 404


def test_a_generated_portfolio_is_the_generators_and_the_engine_admits_it(client, tmp_path, monkeypatch):
    import dataset
    monkeypatch.setattr(dataset, "BUILT_DIR", tmp_path / "built")
    monkeypatch.setenv("JAX_RISK_PORTFOLIOS", str(tmp_path / "built"))
    response = client.post("/portfolios/generate", json={"mix": {"swap": 3, "european": 1}, "currencies": ["USD"],
                                                         "name": "ui-test", "max_age_years": 0})
    assert response.status_code == 200, response.text
    built = response.json()
    request = RunRequestSchema.model_validate(built["requests"][0]).check()
    assert len(request.portfolio) == 4 and built["book"]["trades"] == 4
    assert built["id"] == "built/ui-test/request.json"
    assert client.get(f"/portfolios/{built['id']}").json() == built["requests"][0]
    unsaved = client.post("/portfolios/generate", json={"mix": {"swap": 2}, "currencies": ["USD"], "save": False,
                                                        "max_age_years": 0}).json()
    assert unsaved["id"] is None and len(unsaved["requests"][0]["portfolio"]) == 2
    refused = client.post("/portfolios/generate", json={"mix": {"swap": 1}, "currencies": ["XXX"], "save": False})
    assert refused.status_code == 400


def test_the_page_is_served_beside_the_whole_api(client):
    assert client.get("/").headers["location"] == "/ui/"
    page = client.get("/ui/")
    assert page.status_code == 200 and "app.js" in page.text
    for name in ("app.js", "charts.js", "style.css"):
        assert client.get(f"/ui/{name}").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/runs", "/comparisons", "/precision/formats", "/portfolios", "/portfolios/generate"} <= set(paths)
