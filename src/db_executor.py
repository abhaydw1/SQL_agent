"""
Run a validated SQL query against SQLite, safely.

Safety layer 2 (layer 1 is ast_validator.py):
  * The database is opened READ-ONLY (mode=ro). Even if a write statement got
    past the validator, SQLite itself refuses it.
  * A time limit stops runaway queries (e.g. an accidental cross join of two
    big tables) instead of freezing the app.
  * At most MAX_FETCH_ROWS rows are pulled into Python.

Errors are returned, not raised, because the agent sends them back to the LLM
so it can fix its query ("no such column: b.six" is very useful feedback).

Run directly to see it:  python -m src.db_executor
"""

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src import config


@dataclass
class ExecutionResult:
    ok: bool
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    error: str | None = None
    elapsed_ms: float = 0.0
    truncated: bool = False          # True if there were more than MAX_FETCH_ROWS rows

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=self.columns)


def connect_readonly(db_path: Path = config.DB_PATH) -> sqlite3.Connection:
    """Open SQLite in read-only mode. as_uri() handles spaces and backslashes in Windows paths."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"{db_path} not found. Run: python data/setup_db.py")
    return sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)


def execute_query(sql: str, db_path: Path = config.DB_PATH,
                  timeout_s: float = config.QUERY_TIMEOUT_S,
                  max_rows: int = config.MAX_FETCH_ROWS) -> ExecutionResult:
    start = time.perf_counter()
    deadline = start + timeout_s
    conn = connect_readonly(db_path)
    # SQLite calls this every 10,000 internal steps; returning non-zero aborts the query.
    conn.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 10_000)
    try:
        cursor = conn.execute(sql)
        columns = [d[0] for d in cursor.description or []]
        rows = cursor.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        return ExecutionResult(True, columns, rows[:max_rows], None,
                               (time.perf_counter() - start) * 1000, truncated)
    except sqlite3.Error as e:
        message = str(e)
        if message == "interrupted":
            message = (f"Query was stopped after {timeout_s:g} seconds. It is probably joining "
                       f"tables without a proper ON condition, or scanning far more rows than needed.")
        return ExecutionResult(False, error=message, elapsed_ms=(time.perf_counter() - start) * 1000)
    finally:
        conn.close()


# ---------------------------------------------------------------------- demo
if __name__ == "__main__":
    cases = [
        ("good query",
         "SELECT p.name, SUM(b.sixes) AS sixes FROM batting_innings b "
         "JOIN players p ON p.player_id = b.player_id GROUP BY p.player_id ORDER BY sixes DESC LIMIT 5"),
        ("wrong column (LLM-style mistake)", "SELECT name, SUM(six) FROM batting_innings"),
        ("wrong table", "SELECT * FROM batsmen LIMIT 5"),
        ("write attempt (read-only layer)", "DELETE FROM teams"),
        ("runaway cross join (timeout)",
         "SELECT COUNT(*) FROM batting_innings a, bowling_innings b, match_players c"),
    ]
    for desc, sql in cases:
        r = execute_query(sql, timeout_s=3 if "timeout" in desc else config.QUERY_TIMEOUT_S)
        print(f"--- {desc}  ({r.elapsed_ms:.0f} ms)")
        if r.ok:
            print(r.to_dataframe().to_string(index=False))
        else:
            print(f"ERROR: {r.error}")
        print()
