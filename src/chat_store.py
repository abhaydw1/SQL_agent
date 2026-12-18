"""
Save and reload dashboard conversations in a local SQLite file (data/chats.db).

One row per chat: title, which database it was about, the messages as JSON (answers, SQL,
result tables), and the agent's follow-up memory, so a reopened chat can continue
("now only ODIs") as if it had never been closed. Nothing leaves the laptop.
"""

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

from src import config

CHATS_DB = config.DATA_DIR / "chats.db"


def _connect(path: Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or CHATS_DB)      # looked up at call time, so tests can redirect it
    conn.execute("""CREATE TABLE IF NOT EXISTS chats (
        chat_id     TEXT PRIMARY KEY,
        title       TEXT NOT NULL,
        created_at  TEXT NOT NULL,
        updated_at  TEXT NOT NULL,
        source      TEXT NOT NULL,     -- 'sample' or 'upload'
        db_path     TEXT NOT NULL,     -- database the chat asked about
        data_label  TEXT,              -- e.g. the uploaded file names
        messages    TEXT NOT NULL,     -- JSON list of messages
        history     TEXT NOT NULL      -- JSON list of [question, text]: the agent's follow-up memory
    )""")
    return conn


def _encode_message(msg: dict) -> dict:
    """DataFrames can't go into JSON: store them as columns + rows."""
    out = dict(msg)
    df = out.pop("df", None)
    if isinstance(df, pd.DataFrame):
        out["table"] = {"columns": [str(c) for c in df.columns],
                        "rows": df.astype(object).where(df.notna(), None).values.tolist()}
    return out


def _decode_message(msg: dict) -> dict:
    out = dict(msg)
    table = out.pop("table", None)
    out["df"] = pd.DataFrame(table["rows"], columns=table["columns"]) if table else None
    return out


def new_chat_id() -> str:
    return uuid.uuid4().hex[:12]


def save_chat(chat_id: str, messages: list[dict], history: list, source: str, db_path: Path,
              data_label: str = "", path: Path | None = None) -> None:
    first_question = next((m["text"] for m in messages if m["role"] == "user"), "New chat")
    title = first_question if len(first_question) <= 60 else first_question[:57] + "..."
    now = datetime.now().isoformat(timespec="seconds")
    with _connect(path) as conn:
        conn.execute("""INSERT INTO chats VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(chat_id) DO UPDATE SET title = excluded.title,
                          updated_at = excluded.updated_at, messages = excluded.messages,
                          history = excluded.history""",
                     (chat_id, title, now, now, source, str(db_path), data_label,
                      json.dumps([_encode_message(m) for m in messages], default=str),
                      json.dumps([list(h) for h in history])))


def list_chats(limit: int = 50, path: Path | None = None) -> list[dict]:
    with _connect(path) as conn:
        rows = conn.execute("SELECT chat_id, title, updated_at, source, data_label FROM chats "
                            "ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
    return [dict(zip(("chat_id", "title", "updated_at", "source", "data_label"), r)) for r in rows]


def load_chat(chat_id: str, path: Path | None = None) -> dict | None:
    with _connect(path) as conn:
        row = conn.execute("SELECT source, db_path, data_label, messages, history FROM chats "
                           "WHERE chat_id = ?", (chat_id,)).fetchone()
    if not row:
        return None
    source, db_path, label, messages, history = row
    return {"chat_id": chat_id, "source": source, "db_path": Path(db_path), "data_label": label,
            "messages": [_decode_message(m) for m in json.loads(messages)],
            "history": [tuple(h) for h in json.loads(history)]}


def delete_chat(chat_id: str, path: Path | None = None) -> None:
    with _connect(path) as conn:
        conn.execute("DELETE FROM chats WHERE chat_id = ?", (chat_id,))
