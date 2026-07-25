"""In-process HTTP tests for the FastAPI layer via Starlette's TestClient — no server
process, no open port. Runs the app's real lifespan against a tiny seeded SQLite file so
the endpoint wiring (request models, the shared-connection lock, live-index resolution) is
exercised exactly as in production.

The headline test is the full tier-4 loop over HTTP: a string comes back unresolved, lands
in the queue, gets resolved via POST, and the very next normalize call matches it."""

import pytest
from fastapi.testclient import TestClient

from skilldelta_norm import config, db
import app.main as main


@pytest.fixture
def client(tmp_path, monkeypatch):
    dbp = tmp_path / "api.db"
    conn = db.connect(dbp)
    db.init_schema(conn)
    js = db.insert_skill(conn, "JavaScript", category="tech", source="tech_supplement")
    db.add_alias(conn, js, "js", source="tech_supplement")
    conn.commit()
    conn.close()
    # Point the app's lifespan at the seeded DB (Tier 3 stays off: no embeddings seeded).
    monkeypatch.setattr(config, "DB_PATH", dbp)
    with TestClient(main.app) as c:   # entering the context runs the lifespan
        yield c


def test_healthz(client):
    d = client.get("/healthz").json()
    assert d["status"] == "ok" and d["skills"] == 1 and d["embeddings_loaded"] is False


def test_normalize_exact(client):
    d = client.post("/normalize", json={"raw": "js"}).json()
    assert d["result"]["canonical_name"] == "JavaScript"
    assert d["result"]["method"] == "exact"


def test_normalize_batch(client):
    d = client.post("/normalize", json={"raws": ["js", "JavaScript"]}).json()
    assert [r["canonical_name"] for r in d["results"]] == ["JavaScript", "JavaScript"]


def test_full_unresolved_then_resolve_loop(client):
    # 1. an unknown string comes back null and is enqueued
    assert client.post("/normalize", json={"raw": "langchain"}).json()["result"] is None
    q = client.get("/unresolved?status=pending").json()
    assert any(r["cleaned"] == "langchain" for r in q["unresolved"])
    assert q["counts"].get("pending") == 1

    # 2. resolve it as a brand-new skill over HTTP
    r = client.post("/unresolved/resolve",
                    json={"cleaned": "langchain", "action": "new_skill",
                          "canonical_name": "LangChain"}).json()
    assert r["ok"] and r["canonical_name"] == "LangChain"

    # 3. the live index reflects it immediately — no restart
    d = client.post("/normalize", json={"raw": "langchain"}).json()
    assert d["result"]["canonical_name"] == "LangChain"
    assert d["result"]["method"] == "exact"

    # 4. the queue row is now an audit record, not pending
    assert client.get("/unresolved?status=pending").json()["counts"].get("pending", 0) == 0
    resolved = client.get("/unresolved?status=resolved").json()["unresolved"]
    assert resolved[0]["cleaned"] == "langchain" and resolved[0]["resolution"] == "new_skill"


def test_resolve_as_alias_over_http(client):
    js = 1  # the seeded JavaScript skill
    client.post("/normalize", json={"raw": "ecmascript-2020"})
    r = client.post("/unresolved/resolve",
                    json={"cleaned": "ecmascript-2020", "action": "alias", "skill_id": js}).json()
    assert r["ok"] and r["skill_id"] == js
    d = client.post("/normalize", json={"raw": "ecmascript-2020"}).json()
    assert d["result"]["canonical_name"] == "JavaScript"


def test_resolve_alias_without_skill_id_errors(client):
    client.post("/normalize", json={"raw": "mystery"})
    r = client.post("/unresolved/resolve",
                    json={"cleaned": "mystery", "action": "alias"}).json()
    assert "error" in r and "skill_id" in r["error"]


def test_skills_search(client):
    d = client.get("/skills/search?q=java").json()
    assert any(s["canonical_name"] == "JavaScript" for s in d["skills"])
