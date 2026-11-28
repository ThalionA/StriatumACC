"""Persistence, concurrency, HTTP trust-boundary and evidence-packaging checks for the StriatumACC research board."""
import hashlib
import http.client
import json
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from research_board.backup import backup
from research_board.package_evidence import package
from research_board.server import BoardError, MAX_BODY, Server, Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "board.sqlite3")


def test_persistence_comments_and_audit(store):
    item = store.create({"title": "Can we unify the branches?", "author": "Theo"})
    item = store.update(item["id"], {"version": 1, "status": "checking", "author": "Antigravity"})
    item = store.comment(item["id"], {"kind": "pushback", "body": "Check DP clipping", "author": "Theo"})
    reopened = Store(store.path)
    assert reopened.get(item["id"])["comments"] == item["comments"]
    assert item["version"] == 3
    snapshot = reopened.board(export=True)
    assert snapshot["service"] == "striatum-board"
    assert [e["action"] for e in snapshot["events"]] == ["create", "update", "comment"]


def test_optimistic_edit_conflict(store):
    item = store.create({"title": "Original"})
    store.update(item["id"], {"version": 1, "title": "First writer"})
    with pytest.raises(BoardError) as caught:
        store.update(item["id"], {"version": 1, "title": "Stale writer"})
    assert caught.value.status == 409


def test_dependency_and_parent_cycles_rejected(store):
    a = store.create({"title": "A"})
    b = store.create({"title": "B", "depends_on": [a["id"]], "parent_id": a["id"]})
    for changes in ({"depends_on": [b["id"]]}, {"parent_id": b["id"]},
                    {"depends_on": [a["id"]]}, {"machine_id": b["id"]}):
        with pytest.raises(BoardError):
            store.update(a["id"], {"version": 1, **changes})


def test_seed_json_is_valid(tmp_path):
    seed_path = Path(__file__).resolve().parents[1] / "research_board" / "seed.json"
    s = Store(tmp_path / "seed_check.sqlite3")
    s.seed(seed_path)
    board = s.board(export=True)
    assert len(board["items"]) >= 18
    assert all(e["action"] == "seed" for e in board["events"])


def test_backup_includes_committed_wal(tmp_path):
    source = tmp_path / "live.sqlite3"
    s = Store(source)
    s.create({"title": "Keep this card"})
    saved_path = backup(source, tmp_path / "backups")
    reopened = Store(saved_path)
    assert len(reopened.board()["items"]) == 1


def test_package_handles_spaces_in_striatum_project_paths(tmp_path):
    repo = tmp_path / "repo"
    app = repo / "research_board"
    fig_dir = repo / "Striatum project" / "figures"
    fig_dir.mkdir(parents=True)
    app.mkdir()
    (repo / "NOTES.md").write_text("# Notes")
    (fig_dir / "TCA_Groups_Rank3.png").write_bytes(b"\x89PNG")
    (app / "seed.json").write_text(json.dumps([
        {"source": "NOTES.md\nStriatum project/figures/TCA_Groups_Rank3.png (Rank 3 TCA)"}
    ]))
    output = tmp_path / "static"
    index = package(repo, app, output)
    assert sorted(index) == ["NOTES.md", "Striatum project/figures/TCA_Groups_Rank3.png"]
    url = index["Striatum project/figures/TCA_Groups_Rank3.png"]["url"]
    assert " " not in url
    assert url == "/static/evidence/Striatum_project__figures__TCA_Groups_Rank3.png"
    assert index["NOTES.md"]["sha256"] == hashlib.sha256(b"# Notes").hexdigest()


@pytest.fixture
def live(store):
    server = Server(("127.0.0.1", 0), store)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join()


def call(server, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    data = None if body is None else json.dumps(body)
    defaults = {"Content-Type": "application/json", "X-Board-Client": "test"}
    if headers:
        defaults.update(headers)
    conn.request(method, path, data, defaults)
    response = conn.getresponse()
    raw = response.read()
    conn.close()
    return response.status, json.loads(raw)


def test_http_round_trip_and_cli(live):
    status, health = call(live, "GET", "/api/health")
    assert status == 200 and health["service"] == "striatum-board"
    status, item = call(live, "POST", "/api/items", {"title": "HTTP item"})
    assert status == 201
    status, changed = call(live, "PATCH", "/api/items/" + item["id"], {"version": 1, "status": "checking"})
    assert status == 200 and changed["version"] == 2
    result = subprocess.run([sys.executable, "-m", "research_board.cli", "--url",
                             f"http://127.0.0.1:{live.server_port}", "export"],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True)
    assert len(json.loads(result.stdout)["events"]) == 2
