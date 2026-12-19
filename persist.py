"""Snapshot / restore the connector's sqlite state to a private HF dataset repo.

A free Hugging Face Space has no persistent disk: every restart resets /data.
Without this, the OAuth client + token rows Muse holds would vanish on each
restart and the connector would have to be re-added in Muse.

Uses only the standard library.
"""

import base64
import hashlib
import json
import os
import sqlite3
import sys
import urllib.error
import urllib.request

REPO = os.environ.get("HF_DB_REPO", "").strip()
TOKEN = os.environ.get("HF_TOKEN", "").strip()
DATA_DIR = os.environ.get("DATA_DIR", "/data")
DB = os.path.join(DATA_DIR, "connector.db")
SNAP = "/tmp/connector-snapshot.db"
HASH_FILE = os.path.join(DATA_DIR, ".last_backup_sha")


def _log(msg: str) -> None:
    print(f"[persist] {msg}", flush=True)


def restore() -> None:
    if not REPO or not TOKEN:
        _log("restore skipped: no HF_DB_REPO/HF_TOKEN")
        return
    if os.path.exists(DB):
        _log("local db already present, keeping it")
        return
    os.makedirs(DATA_DIR, exist_ok=True)
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/connector.db"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {TOKEN}"})
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            body = resp.read()
    except urllib.error.HTTPError as e:
        _log(f"restore: nothing to restore (HTTP {e.code})")
        return
    except Exception as e:  # noqa: BLE001
        _log(f"restore failed: {e!r}")
        return
    if not body.startswith(b"SQLite format 3"):
        _log("restore: remote file is not a sqlite db, ignoring")
        return
    with open(DB, "wb") as f:
        f.write(body)
    _log(f"restored db ({len(body)} bytes)")


def _snapshot() -> bytes:
    if os.path.exists(SNAP):
        os.remove(SNAP)
    src = sqlite3.connect(DB)
    dst = sqlite3.connect(SNAP)
    with dst:
        src.backup(dst)
    dst.close()
    src.close()
    with open(SNAP, "rb") as f:
        return f.read()


def backup() -> None:
    if not REPO or not TOKEN or not os.path.exists(DB):
        return
    try:
        data = _snapshot()
    except Exception as e:  # noqa: BLE001
        _log(f"snapshot failed: {e!r}")
        return
    sha = hashlib.sha256(data).hexdigest()
    try:
        with open(HASH_FILE) as f:
            if f.read().strip() == sha:
                return
    except FileNotFoundError:
        pass
    lines = [
        json.dumps({"key": "header", "value": {"summary": "connector state snapshot", "description": ""}}),
        json.dumps(
            {
                "key": "file",
                "value": {
                    "path": "connector.db",
                    "encoding": "base64",
                    "content": base64.b64encode(data).decode(),
                },
            }
        ),
    ]
    body = ("\n".join(lines)).encode()
    req = urllib.request.Request(
        f"https://huggingface.co/api/datasets/{REPO}/commit/main",
        data=body,
        method="POST",
        headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/x-ndjson"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            resp.read()
    except urllib.error.HTTPError as e:
        _log(f"backup failed: HTTP {e.code} {e.read()[:200]!r}")
        return
    except Exception as e:  # noqa: BLE001
        _log(f"backup failed: {e!r}")
        return
    with open(HASH_FILE, "w") as f:
        f.write(sha)
    _log(f"backed up {sha[:10]} ({len(data)} bytes)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "restore":
        restore()
    elif cmd == "backup":
        backup()
    else:
        raise SystemExit("usage: persist.py restore|backup")
