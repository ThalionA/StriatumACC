"""Private-network research board for StriatumACC. Run with python -m research_board.server --help."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import unquote, urlsplit
import uuid

KINDS = {"question", "idea", "task", "meeting", "machine", "run"}
STATUSES = {"proposed", "ready", "running", "checking", "interpreted", "blocked", "parked"}
COMMENT_KINDS = {"comment", "proposal", "pushback", "meeting"}
LIMITS = {"title": 240, "summary": 30000, "next_step": 12000, "decision": 12000,
          "source": 12000, "owner": 160, "author": 160, "kind": 32, "status": 32,
          "subject": 16, "priority": 1, "result": 12000, "checked_at": 40,
          "done_when": 12000, "decision_outcome": 12000, "machine_id": 80, "parent_id": 80}
FIELDS = set(LIMITS) | {"depends_on"}
SUBJECTS = {"", "admin", "x", *"abcdefgh"}
MAX_BODY = 128 * 1024
STATIC = Path(__file__).parent / "static"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class BoardError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def text_field(value, name, limit, required=False):
    if not isinstance(value, str) or len(value) > limit:
        raise BoardError(f"{name} must be text of at most {limit} characters")
    if required and not value.strip():
        raise BoardError(f"{name} is required")
    return value


def validate_fields(data, extra=()):
    if not isinstance(data, dict):
        raise BoardError("Expected a JSON object")
    unknown = set(data) - FIELDS - set(extra)
    if unknown:
        raise BoardError("Unknown fields: " + ", ".join(sorted(unknown)))
    for key in set(data) & set(LIMITS):
        text_field(data[key], key, LIMITS[key], key in {"title", "author"})
    if "kind" in data and data["kind"] not in KINDS:
        raise BoardError("Unknown item kind")
    if "status" in data and data["status"] not in STATUSES:
        raise BoardError("Unknown item status")
    if "subject" in data and data["subject"] not in SUBJECTS:
        raise BoardError("Unknown subject")
    if "priority" in data and data["priority"] not in {"", "1", "2", "3"}:
        raise BoardError("Priority must be empty, 1, 2 or 3")
    if data.get("checked_at"):
        try:
            stamp = datetime.fromisoformat(data["checked_at"].replace("Z", "+00:00"))
            if stamp.utcoffset() is None:
                raise ValueError()
        except ValueError:
            raise BoardError("checked_at must be an ISO timestamp with timezone") from None
    if "depends_on" in data:
        refs = data["depends_on"]
        if (not isinstance(refs, list) or len(refs) > 100
                or any(not isinstance(ref, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", ref) for ref in refs)
                or len(set(refs)) != len(refs)):
            raise BoardError("depends_on must be a list of at most 100 unique card IDs")


class Store:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY, document TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS comments (
                    id TEXT PRIMARY KEY, item_id TEXT NOT NULL REFERENCES items(id),
                    document TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS comments_item ON comments(item_id);
                CREATE TABLE IF NOT EXISTS events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT, document TEXT NOT NULL);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def item(db, item_id):
        row = db.execute("SELECT document FROM items WHERE id=?", (item_id,)).fetchone()
        if not row:
            raise BoardError("Item not found", 404)
        item = {**dict.fromkeys(LIMITS, ""), "depends_on": [], **json.loads(row[0])}
        item["comments"] = [json.loads(row[0]) for row in db.execute(
            "SELECT document FROM comments WHERE item_id=? ORDER BY rowid", (item_id,))]
        return item

    @staticmethod
    def event(db, action, item_id, author, details):
        event = {"action": action, "item_id": item_id, "author": author,
                 "created_at": now(), "details": details}
        db.execute("INSERT INTO events(document) VALUES (?)", (json.dumps(event),))

    def get(self, item_id):
        with self.connect() as db:
            return self.item(db, item_id)

    def history(self, item_id):
        with self.connect() as db:
            db.execute("BEGIN")
            self.item(db, item_id)
            events = [dict(json.loads(document), sequence=sequence) for sequence, document in
                      db.execute("SELECT sequence,document FROM events ORDER BY sequence")]
            return {"item_id": item_id, "events": [e for e in events if e["item_id"] == item_id]}

    def board(self, export=False):
        with self.connect() as db:
            db.execute("BEGIN")
            items = [self.item(db, row[0]) for row in db.execute("SELECT id FROM items")]
            items.sort(key=lambda item: item["updated_at"], reverse=True)
            result = {"service": "striatum-board", "items": items,
                      "updated_at": max((x["updated_at"] for x in items), default=None)}
            if export:
                result["exported_at"] = now()
                result["schema_version"] = 1
                result["events"] = [dict(json.loads(row[1]), sequence=row[0])
                                    for row in db.execute("SELECT sequence,document FROM events ORDER BY sequence")]
            return result

    @staticmethod
    def validate_references(db, item):
        documents = {key: json.loads(value) for key, value in db.execute("SELECT id,document FROM items")}
        documents[item["id"]] = item
        for ref in [*item["depends_on"], item["parent_id"], item["machine_id"]]:
            if ref and (ref == item["id"] or ref not in documents):
                raise BoardError("References must name an existing, different card")
        if item["machine_id"] and documents[item["machine_id"]]["kind"] != "machine":
            raise BoardError("machine_id must reference a machine card")
        if item["kind"] != "machine" and any(x.get("machine_id") == item["id"] for x in documents.values()):
            raise BoardError("A referenced machine must remain a machine card")
        for relation in ("depends_on", "parent_id"):
            pending = list(item["depends_on"]) if relation == "depends_on" else [item["parent_id"]]
            seen = set()
            while pending:
                ref = pending.pop()
                if not ref or ref in seen:
                    continue
                if ref == item["id"]:
                    raise BoardError("Dependencies and parent links must not contain cycles")
                seen.add(ref)
                value = documents[ref].get(relation, [] if relation == "depends_on" else "")
                pending.extend(value if relation == "depends_on" else [value])

    @staticmethod
    def create_in(db, data, seed=False):
        validate_fields(data, ("id", "created_at", "updated_at") if seed else ())
        if "title" not in data:
            raise BoardError("title is required")
        stamp = now()
        item = {key: "" for key in LIMITS}
        item["depends_on"] = []
        item.update(kind="idea", status="proposed", author="Unspecified")
        item.update(data)
        item.update(id=data.get("id", str(uuid.uuid4())), version=1)
        if not isinstance(item["id"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", item["id"]):
            raise BoardError("Invalid seed id")
        for field in ("created_at", "updated_at"):
            value = data.get(field, stamp)
            try:
                datetime.fromisoformat(value.replace("Z", "+00:00"))
            except (AttributeError, TypeError, ValueError):
                raise BoardError(f"{field} must be an ISO timestamp") from None
            item[field] = value
        Store.validate_references(db, item)
        db.execute("INSERT INTO items(id,document) VALUES (?,?)", (item["id"], json.dumps(item)))
        Store.event(db, "seed" if seed else "create", item["id"], item["author"], item)
        return dict(item, comments=[])

    def create(self, data):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            return self.create_in(db, data)

    def seed(self, path):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT COUNT(*) FROM items").fetchone()[0]:
                return
            data = json.loads(Path(path).read_text())
            if not isinstance(data, list):
                raise BoardError("Seed must be a JSON list")
            for item in data:
                self.create_in(db, item, seed=True)

    def update(self, item_id, data):
        validate_fields(data, ("version", "resume_reason"))
        if type(data.get("version")) is not int or data["version"] < 1:
            raise BoardError("A positive integer version is required")
        if "resume_reason" in data:
            text_field(data["resume_reason"], "resume_reason", 4000)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = self.item(db, item_id)
            if data["version"] != previous["version"]:
                raise BoardError("This item changed. Reload it before saving your edits.", 409)
            if previous["status"] == "parked" and data.get("status", "parked") != "parked":
                if not data.get("resume_reason", "").strip():
                    raise BoardError("Resuming a parked item requires resume_reason")
            item = {key: value for key, value in previous.items() if key != "comments"}
            item.update({key: value for key, value in data.items() if key in FIELDS})
            self.validate_references(db, item)
            item.update(version=previous["version"] + 1, updated_at=now())
            db.execute("UPDATE items SET document=? WHERE id=?", (json.dumps(item), item_id))
            self.event(db, "update", item_id, data.get("author", "Unspecified"),
                       {"before": {key: value for key, value in previous.items() if key != "comments"},
                        "after": item, "resume_reason": data.get("resume_reason", "")})
            return dict(item, comments=previous["comments"])

    def comment(self, item_id, data):
        if not isinstance(data, dict) or set(data) - {"author", "kind", "body"}:
            raise BoardError("Comment accepts author, kind and body")
        author = text_field(data.get("author", "Unspecified"), "author", 160, True)
        body = text_field(data.get("body", ""), "body", 30000, True)
        kind = data.get("kind", "comment")
        if not isinstance(kind, str) or kind not in COMMENT_KINDS:
            raise BoardError("Unknown comment kind")
        stamp = now()
        comment = {"id": str(uuid.uuid4()), "author": author, "kind": kind,
                   "body": body, "created_at": stamp}
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            item = self.item(db, item_id)
            db.execute("INSERT INTO comments(id,item_id,document) VALUES (?,?,?)",
                       (comment["id"], item_id, json.dumps(comment)))
            del item["comments"]
            item.update(updated_at=stamp, version=item["version + 1" if False else "version"] + 1)
            db.execute("UPDATE items SET document=? WHERE id=?", (json.dumps(item), item_id))
            self.event(db, "comment", item_id, author, comment)
            return self.item(db, item_id)


class Handler(BaseHTTPRequestHandler):
    def guard(self, mutation=False):
        authority = self.headers.get("Host", "")
        try:
            parsed = urlsplit("//" + authority)
            host = parsed.hostname
            port = parsed.port
        except ValueError:
            raise BoardError("Invalid Host", 403) from None
        if (host not in self.server.allowed_hosts or parsed.username or parsed.password
                or parsed.path or not authority or port not in (None, self.server.server_port)):
            raise BoardError("Host is not allowed", 403)
        origin = self.headers.get("Origin")
        if origin is not None and origin not in {"http://" + authority, "https://" + authority}:
            raise BoardError("Origin is not allowed", 403)
        if mutation and not self.headers.get("X-Board-Client", "").strip():
            raise BoardError("X-Board-Client header is required", 403)

    def respond(self, status, body, mime="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        if self.headers.get("Transfer-Encoding"):
            raise BoardError("Transfer-Encoding is not supported")
        if self.headers.get_content_type() != "application/json":
            raise BoardError("Content-Type must be application/json", 415)
        try:
            size = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            raise BoardError("Invalid Content-Length") from None
        if size < 0 or size > MAX_BODY:
            raise BoardError("JSON body must be no larger than 128 KB", 413)
        try:
            return json.loads(self.rfile.read(size))
        except (ValueError, UnicodeDecodeError):
            raise BoardError("Invalid JSON") from None

    def dispatch(self):
        try:
            mutation = self.command in {"POST", "PATCH", "DELETE", "PUT"}
            self.guard(mutation)
            path = urlsplit(self.path).path
            store = self.server.store
            if self.command == "GET":
                if path == "/api/health":
                    return self.respond(200, {"service": "striatum-board", "status": "ok"})
                if path in {"/api/board", "/api/export"}:
                    return self.respond(200, store.board(export=path == "/api/export"))
                match = re.fullmatch(r"/api/items/([A-Za-z0-9_-]{1,80})(/history)?", path)
                if match:
                    return self.respond(200, store.history(match[1]) if match[2] else store.get(match[1]))
                relative = "index.html" if path in {"/", "/index.html"} else unquote(path[8:]) if path.startswith("/static/") else ""
                if relative:
                    filename = Path(relative)
                    mime = {".html": "text/html", ".js": "text/javascript", ".css": "text/css",
                            ".txt": "text/plain", ".md": "text/plain", ".png": "image/png"}.get(filename.suffix)
                    if relative == "evidence_manifest.json":
                        mime = "application/json"
                    candidate = STATIC / filename
                    safe = (not filename.is_absolute() and ".." not in filename.parts
                            and candidate.resolve().is_relative_to(STATIC.resolve())
                            and not any((STATIC.joinpath(*filename.parts[:n])).is_symlink()
                                        for n in range(1, len(filename.parts) + 1)))
                    if safe and mime:
                        if relative == "source_index.js" and not candidate.exists():
                            return self.respond(200, b"window.BOARD_SOURCES = {};", "text/javascript; charset=utf-8")
                        if candidate.is_file():
                            content_type = mime if mime == "image/png" else mime + "; charset=utf-8"
                            return self.respond(200, candidate.read_bytes(), content_type)
            elif self.command == "POST" and path == "/api/items":
                return self.respond(201, store.create(self.body()))
            else:
                match = re.fullmatch(r"/api/items/([A-Za-z0-9_-]{1,80})(/comments)?", path)
                if match and self.command == "PATCH" and not match[2]:
                    return self.respond(200, store.update(match[1], self.body()))
                if match and self.command == "POST" and match[2]:
                    return self.respond(201, store.comment(match[1], self.body()))
            raise BoardError("Not found", 404)
        except BoardError as exc:
            self.respond(exc.status, {"error": str(exc)})
        except (sqlite3.Error, OSError):
            self.log_error("Storage unavailable")
            self.respond(503, {"error": "Storage unavailable; try again later"})

    do_GET = dispatch
    do_POST = dispatch
    do_PATCH = dispatch
    do_PUT = dispatch
    do_DELETE = dispatch


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, store, public_hosts=()):
        super().__init__(address, Handler)
        self.store = store
        self.allowed_hosts = {"localhost", "127.0.0.1", address[0], *public_hosts}

    def get_request(self):
        sock, address = super().get_request()
        sock.settimeout(15)
        return sock, address


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8772)
    parser.add_argument("--public-host", action="append", default=[], help="Additional allowed hostname, without port")
    parser.add_argument("--seed", type=Path, help="Import this list only when the database is empty")
    args = parser.parse_args()
    store = Store(args.db)
    if args.seed:
        store.seed(args.seed)
    server = Server((args.host, args.port), store, args.public_host)
    print(f"Research board: http://{args.host}:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
