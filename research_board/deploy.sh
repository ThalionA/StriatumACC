#!/usr/bin/env bash
# Install or update the StriatumACC research board on this Mac: back up, package evidence, copy, load launchd, verify.
# Run from the repository root: research_board/deploy.sh
set -euo pipefail

BOARD_URL=http://100.71.46.21:8772
PYTHON=/opt/homebrew/bin/python3
# Must match the paths in deploy/*.plist.
ROOT="/Users/theoamvr/Library/Application Support/striatum-board"
APP="$ROOT/app"
DB="$ROOT/board.sqlite3"
BACKUPS="$ROOT/backups"
AGENTS=/Users/theoamvr/Library/LaunchAgents
LOG=/Users/theoamvr/Library/Logs/striatum-board.log
SERVER=com.theoamvr.striatum-board
BACKUP=com.theoamvr.striatum-board.backup
DOMAIN="gui/$(id -u)"

cd "$(dirname "$0")"
work=$(mktemp -d)

export_backup() {
  "$PYTHON" - "$1" <<'EOF'
import json, sqlite3, sys
from pathlib import Path
db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
comments = {}
for item_id, document in db.execute("SELECT item_id, document FROM comments ORDER BY rowid"):
    comments.setdefault(item_id, []).append(json.loads(document))
items = [dict(json.loads(document), comments=comments.get(item_id, []))
         for item_id, document in db.execute("SELECT id, document FROM items")]
events = [dict(json.loads(document), sequence=sequence)
          for sequence, document in db.execute("SELECT sequence, document FROM events ORDER BY sequence")]
db.close()
json.dump({"items": items, "events": events}, sys.stdout)
EOF
}

check() {
  "$PYTHON" - "$@" <<'EOF'
import json, sys
docs = [json.load(open(path)) for path in sys.argv[1:]]
counts = [(len(d["items"]), sum(len(i["comments"]) for i in d["items"]), len(d["events"])) for d in docs]
for label, (items, comments, events) in zip(("Before", "After") if len(docs) == 2 else ("Board",), counts):
    print(f"{label}: {items} items, {comments} comments, {events} events")
if len(docs) == 2:
    missing = sorted({i["id"] for i in docs[0]["items"]} - {i["id"] for i in docs[1]["items"]})
    if missing or counts[1][1] < counts[0][1] or counts[1][2] < counts[0][2]:
        sys.exit(f"DEPLOY CHECK FAILED: missing items {missing}, comments {counts[0][1]} -> {counts[1][1]}, "
                 f"events {counts[0][2]} -> {counts[1][2]}. Restore from the backup printed above.")
    after_comments = {c['id']: c for item in docs[1]['items'] for c in item['comments']}
    after_events = {e['sequence']: e for e in docs[1]['events']}
    if any(after_comments.get(c['id']) != c for item in docs[0]['items'] for c in item['comments']):
        sys.exit('DEPLOY CHECK FAILED: an earlier comment changed or disappeared.')
    if any(after_events.get(e['sequence']) != e for e in docs[0]['events']):
        sys.exit('DEPLOY CHECK FAILED: an earlier event changed or disappeared.')
    print("Verified: every earlier item is present; all earlier comments and events are unchanged.")
EOF
}

echo "1/6 Backing up $DB"
before= backup=
if [[ -f $DB ]]; then
  backup=$("$PYTHON" backup.py --db "$DB" --destination "$BACKUPS")
  echo "Backup: $backup"
  before="$work/before.json"
  export_backup "$backup" > "$before"
  check "$before"
else
  echo "WARNING: no database at $DB. The server will create a fresh board from seed.json;" \
       "if a board should exist, stop now and copy it there." >&2
fi

echo "2/6 Packaging evidence referenced by seed.json${before:+ and the current cards}"
if [[ -n $before ]]; then
  "$PYTHON" package_evidence.py --board "$before"
else
  "$PYTHON" package_evidence.py
fi

echo "3/6 Copying the application into $APP (no deletions)"
mkdir -p "$APP"
rsync -a --exclude __pycache__ --exclude runtime/ \
  server.py cli.py backup.py __init__.py seed.json README.md .gitignore deploy static "$APP/"

echo "4/6 Installing and loading the launchd agents"
for label in "$SERVER" "$BACKUP"; do
  plist="$AGENTS/$label.plist"
  changed=
  if ! cmp -s "deploy/$label.plist" "$plist"; then
    cp "deploy/$label.plist" "$plist"
    changed=1
    echo "Installed $plist"
  fi
  if ! launchctl print "$DOMAIN/$label" >/dev/null 2>&1; then
    launchctl bootstrap "$DOMAIN" "$plist"
  elif [[ -n $changed ]]; then
    launchctl bootout "$DOMAIN/$label"
    launchctl bootstrap "$DOMAIN" "$plist"
  elif [[ $label == "$SERVER" ]]; then
    launchctl kickstart -k "$DOMAIN/$label"
  fi
done

echo "5/6 Waiting for $BOARD_URL/api/health"
deadline=$((SECONDS + 20))
until curl -fs -m 2 "$BOARD_URL/api/health" >/dev/null; do
  if (( SECONDS >= deadline )); then
    echo "Board not healthy after 20 s. Last log lines ($LOG):" >&2
    tail -20 "$LOG" >&2 || true
    exit 1
  fi
  sleep 1
done

echo "6/6 Checking that nothing was lost"
curl -fsS "$BOARD_URL/api/export" -o "$work/after.json"
if [[ -n $before ]]; then
  check "$before" "$work/after.json"
else
  check "$work/after.json"
fi
echo "Deployed. Exports kept in $work${backup:+; backup at $backup}"
