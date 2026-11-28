"""Read and edit the shared StriatumACC research board from any Python-equipped agent."""
import argparse
import getpass
import json
import os
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request(url, path, method="GET", payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(url.rstrip("/") + path, data=data, method=method,
                  headers={"Content-Type": "application/json", "X-Board-Client": "research-board-cli"})
    try:
        with urlopen(req, timeout=20) as response:
            return json.load(response)
    except HTTPError as exc:
        try:
            message = json.load(exc).get("error", str(exc))
        except (ValueError, AttributeError):
            message = str(exc)
        raise SystemExit(f"Board request failed ({exc.code}): {message}") from None
    except (URLError, TimeoutError) as exc:
        raise SystemExit(f"Cannot reach the shared board at {url}: {exc}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("STRIATUM_BOARD_URL", "http://100.71.46.21:8772"))
    parser.add_argument("--author", default=os.environ.get("BOARD_AUTHOR", getpass.getuser()))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="Full board as JSON")
    sub.add_parser("export", help="Complete JSON snapshot, including comments and audit events")
    get = sub.add_parser("get")
    get.add_argument("id")
    history = sub.add_parser("history", help="One item's audit events, oldest first")
    history.add_argument("id")
    for name in ("create", "update"):
        command = sub.add_parser(name)
        if name == "update":
            command.add_argument("id")
        command.add_argument("--file", type=Path, help="JSON input file; defaults to stdin. Supply version for stale-edit protection.")
    comment = sub.add_parser("comment")
    comment.add_argument("id")
    comment.add_argument("--kind", choices=("comment", "proposal", "pushback", "meeting"), default="comment")
    comment.add_argument("--body", help="Comment text; defaults to stdin")
    args = parser.parse_args()
    if args.command in {"list", "export", "get", "history"}:
        item = "/api/items/" + getattr(args, "id", "")
        path = {"list": "/api/board", "export": "/api/export", "get": item, "history": item + "/history"}[args.command]
        result = request(args.url, path)
    elif args.command == "comment":
        result = request(args.url, "/api/items/" + args.id + "/comments", "POST",
                         {"author": args.author, "kind": args.kind,
                          "body": args.body if args.body is not None else sys.stdin.read()})
    else:
        try:
            payload = json.loads(args.file.read_text() if args.file else sys.stdin.read())
        except (ValueError, OSError) as exc:
            parser.error(f"Cannot read JSON input: {exc}")
        if not isinstance(payload, dict):
            parser.error("JSON input must be an object")
        payload.setdefault("author", args.author)
        if args.command == "create":
            result = request(args.url, "/api/items", "POST", payload)
        else:
            path = "/api/items/" + args.id
            if "version" not in payload:
                payload["version"] = request(args.url, path)["version"]
            result = request(args.url, path, "PATCH", payload)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
