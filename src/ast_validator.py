"""
Check that LLM-written SQL is a single, read-only query before it is run.

Why parse instead of searching the text for words like DELETE?
  * Text search blocks safe queries:  ... WHERE name = 'Delete Me'
  * Text search misses tricks:        SELECT 1; DROP TABLE players
sqlglot turns the SQL into a tree (AST) and we check the tree's structure.

Rules:
  1. It must parse as SQLite SQL       -> otherwise return the parse error (fed back to the LLM)
  2. Exactly one statement             -> blocks "SELECT ...; DROP ..."
  3. The statement must be a query     -> SELECT / WITH ... SELECT / UNION etc.
  4. No write or admin nodes anywhere  -> INSERT, UPDATE, DELETE, DROP, PRAGMA, ATTACH, ...
  5. No dangerous functions            -> load_extension() and friends
  6. Add LIMIT if missing              -> keeps results small for the UI

The database is also opened read-only when queries run (db_executor.py), so
this is the first of two safety layers, not the only one.

Run directly to see it on sample queries:  python -m src.ast_validator
"""

import logging
import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from src import config

logging.getLogger("sqlglot").setLevel(logging.ERROR)   # hide "falling back to Command" warnings

# Node types that change data or the database itself. A read-only query never contains these.
FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Drop, exp.Create, exp.Alter,
    exp.TruncateTable, exp.Command, exp.Pragma, exp.Attach, exp.Detach, exp.Transaction,
    exp.Commit, exp.Set, exp.Analyze,
)
# SQLite functions that can load code or touch files.
FORBIDDEN_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}

ANSI_CODES = re.compile(r"\x1b\[[0-9;]*m")


@dataclass
class ValidationResult:
    ok: bool
    sql: str                      # cleaned SQL to run (with LIMIT added); the input if not ok
    error: str | None = None      # plain-English reason, shown to the LLM on retry
    tables: list[str] = field(default_factory=list)   # tables the query reads
    limit_added: bool = False


def strip_markdown(sql: str) -> str:
    """LLMs often wrap SQL in ```sql ... ``` fences; remove them and trailing semicolons."""
    sql = sql.strip()
    fence = re.match(r"^```(?:sql|sqlite)?\s*(.*?)\s*```$", sql, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        sql = fence.group(1)
    return sql.strip().rstrip(";").strip()


def validate_sql(sql: str, add_limit: bool = True, limit: int = config.RESULT_LIMIT) -> ValidationResult:
    cleaned = strip_markdown(sql or "")
    if not cleaned:
        return ValidationResult(False, sql, "Empty query.")

    # 1. Parse
    try:
        statements = [s for s in sqlglot.parse(cleaned, read="sqlite") if s is not None]
    except ParseError as e:
        message = ANSI_CODES.sub("", str(e)).splitlines()[0]
        return ValidationResult(False, sql, f"SQL syntax error: {message}")

    # 2. One statement only
    if len(statements) != 1:
        return ValidationResult(False, sql, f"Expected exactly one SQL statement, got {len(statements)}.")
    tree = statements[0]

    # 3. Must be a query
    if not isinstance(tree, exp.Query):
        kind = type(tree).__name__.upper()
        return ValidationResult(False, sql, f"Only SELECT queries are allowed, got {kind}.")

    # 4 + 5. Walk every node in the tree
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            return ValidationResult(False, sql, f"Query contains a forbidden {type(node).__name__.upper()} operation.")
        if isinstance(node, exp.Func):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name in FORBIDDEN_FUNCTIONS:
                return ValidationResult(False, sql, f"Function {name}() is not allowed.")
        if isinstance(node, exp.Select) and node.args.get("into"):
            return ValidationResult(False, sql, "SELECT ... INTO is not allowed.")

    # Tables read (CTE names are temporary, so leave them out)
    cte_names = {cte.alias_or_name for cte in tree.find_all(exp.CTE)}
    tables = sorted({t.name for t in tree.find_all(exp.Table) if t.name and t.name not in cte_names})

    # 6. LIMIT
    limit_added = False
    if add_limit and not tree.args.get("limit"):
        tree = tree.limit(limit)
        limit_added = True

    return ValidationResult(True, tree.sql(dialect="sqlite"), None, tables, limit_added)


# ---------------------------------------------------------------------- demo
if __name__ == "__main__":
    cases = [
        # (description, sql, should_pass)
        ("simple select", "SELECT name FROM players", True),
        ("already has LIMIT", "SELECT name FROM players LIMIT 5", True),
        ("markdown fences", "```sql\nSELECT COUNT(*) FROM matches;\n```", True),
        ("CTE", "WITH t AS (SELECT team_id FROM teams) SELECT * FROM t", True),
        ("UNION", "SELECT name FROM teams UNION SELECT name FROM venues", True),
        ("word DELETE inside a string", "SELECT * FROM players WHERE name = 'Delete Me'", True),
        ("trailing comment", "SELECT name FROM teams -- all teams", True),
        ("join + group",
         "SELECT p.name, SUM(b.sixes) FROM batting_innings b JOIN players p "
         "ON p.player_id = b.player_id GROUP BY p.player_id ORDER BY 2 DESC", True),
        ("DELETE", "DELETE FROM players", False),
        ("DROP", "DROP TABLE players", False),
        ("stacked statements", "SELECT 1; DROP TABLE players", False),
        ("UPDATE", "UPDATE players SET name = 'x'", False),
        ("INSERT", "INSERT INTO teams VALUES (999, 'Hackers')", False),
        ("PRAGMA", "PRAGMA table_info(players)", False),
        ("ATTACH", "ATTACH DATABASE 'other.db' AS o", False),
        ("load_extension", "SELECT load_extension('evil.dll')", False),
        ("typo", "SELEC name FROM players", False),
        ("incomplete", "SELECT name FROM players WHERE", False),
        ("empty", "   ", False),
    ]
    failures = 0
    for desc, sql, should_pass in cases:
        r = validate_sql(sql)
        mark = "ok " if r.ok == should_pass else "BUG"
        failures += r.ok != should_pass
        detail = r.sql if r.ok else r.error
        print(f"[{mark}] {desc:<28} {'PASS' if r.ok else 'BLOCK'}  {detail}")
    print(f"\n{len(cases) - failures}/{len(cases)} behaved as expected")
