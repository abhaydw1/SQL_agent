"""Spider -> training examples in the agent's exact prompt format. Embedded in the Kaggle notebook.
Needs: the project's src/ package importable, SPIDER = folder with train_spider.json, dev.json, database/."""
import json
import random
import re
from pathlib import Path

import sqlglot
from sqlglot import exp

from src.agent_loop import SQLAgent
from src.ast_validator import validate_sql
from src.db_executor import execute_query
from src.llm_client import build_messages

BLOCKED = re.compile(r"cricket|wicket|batsm|batter|bowler|innings", re.I)   # keep the benchmark unseen
_agents: dict[str, SQLAgent | None] = {}


def agent_for(spider: Path, db_id: str) -> SQLAgent | None:
    if db_id not in _agents:
        try:
            _agents[db_id] = SQLAgent(spider / "database" / db_id / f"{db_id}.sqlite")
        except Exception:
            _agents[db_id] = None
    return _agents[db_id]


def fix_quotes(sql: str) -> str:
    """Spider writes strings as "Yes"; in SQLite double quotes mean names. Use 'Yes'."""
    return re.sub(r'"([^"]*)"', lambda m: "'" + m.group(1).replace("'", "''") + "'", sql)


def run(sql: str, db: Path):
    check = validate_sql(sql)
    if not check.ok:
        return None, check
    return execute_query(check.sql, db), check


def reasoning_for(tree: exp.Expression) -> str:
    """1-3 short sentences: tables, joins, filters (what SYSTEM_PROMPT asks for)."""
    tables = list(dict.fromkeys(t.name for t in tree.find_all(exp.Table)))
    joins = [j.args["on"].sql() for j in tree.find_all(exp.Join) if j.args.get("on")]
    s = [f"Use {', '.join(tables)}" + (f", joined on {' and '.join(joins)}." if joins else ".")]
    where = tree.find(exp.Where)
    if where:
        s.append(f"Filter {where.this.sql()}.")
    group = tree.find(exp.Group)
    if group:
        g = f"Group by {', '.join(e.sql() for e in group.expressions)}"
        having = tree.find(exp.Having)
        s.append(g + (f" and keep groups with {having.this.sql()}." if having else "."))
    elif tree.find(exp.Order):
        s.append(f"Order by {', '.join(e.sql() for e in tree.find(exp.Order).expressions)}.")
    return " ".join(s[:3])[:400]


def wrong_alias(sql: str, tree: exp.Expression, rng: random.Random) -> str | None:
    """A typical small-model mistake: a column taken from the wrong joined table (T2.name instead of T1.name)."""
    aliases = list(dict.fromkeys(t.alias for t in tree.find_all(exp.Table) if t.alias))
    cols = [c for c in tree.find_all(exp.Column) if c.table in aliases]
    if len(aliases) < 2 or not cols:
        return None
    c = rng.choice(cols)
    other = rng.choice([a for a in aliases if a != c.table])
    bad = re.sub(rf"\b{re.escape(c.table)}\.{re.escape(c.name)}\b", f"{other}.{c.name}", sql, count=1)
    return bad if bad != sql else None


def make_example(item: dict, spider: Path, rng: random.Random, p_retry: float = 0.0) -> dict | None:
    q = item["question"].strip()
    if BLOCKED.search(q):
        return None
    agent = agent_for(spider, item["db_id"])
    if agent is None:
        return None
    db = agent.db_path
    sql = fix_quotes(" ".join(item["query"].split()).rstrip(";"))
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
        res, check = run(sql, db)
        if not res or not res.ok or not res.rows or all(v is None for r in res.rows for v in r):
            return None
        orig = execute_query(" ".join(item["query"].split()).rstrip(";"), db)   # quote fix must not change rows
        if orig.ok and sorted(map(repr, orig.rows[:50])) != sorted(map(repr, res.rows[:50])):
            return None
        # Same tables + text the agent would send; add any table the pruner missed so the answer is possible.
        pruned = agent.pruner.prune(q)
        tables = list(pruned.tables) + [t for t in check.tables if t not in pruned.tables]
        schema = agent.pruner.render(tables, pruned.value_hints)
        failed = []
        if p_retry and rng.random() < p_retry:
            bad = wrong_alias(sql, tree, rng)
            if bad:
                bres, bcheck = run(bad, db)
                if bres is not None and not bres.ok:
                    hint, _ = agent.explain_error(bres.error, bcheck.tables, bcheck.sql)
                    failed = [(bad, f"{bres.error}. {hint}".strip(". ") if hint else bres.error)]
        messages = build_messages(pruned.question, schema, None, failed)
        answer = json.dumps({"reasoning": reasoning_for(tree), "sql": sql})
    except Exception:
        return None
    return {"messages": messages, "answer": answer, "sql": sql, "db_id": item["db_id"],
            "retry": bool(failed), "n_tables": len(tables)}


def build(spider: Path, split_files: list[str], n: int, seed: int = 42, p_retry: float = 0.0) -> list[dict]:
    rng = random.Random(seed)
    items = [x for f in split_files for x in json.load(open(spider / f, encoding="utf-8"))]
    rng.shuffle(items)
    out, seen = [], set()
    for item in items:
        key = (item["db_id"], item["question"].strip().lower())
        if key in seen:
            continue
        seen.add(key)
        ex = make_example(item, spider, rng, p_retry)
        if ex:
            out.append(ex)
            if len(out) >= n:
                break
    return out


if __name__ == "__main__":
    import sys
    from collections import Counter
    spider = Path(sys.argv[1])
    n = int(sys.argv[2])
    exs = build(spider, ["train_spider.json", "train_others.json"], n, p_retry=0.6)
    print(f"kept {len(exs)}; retry {sum(e['retry'] for e in exs)}; dbs {len({e['db_id'] for e in exs})}")
    print("tables per prompt", Counter(e["n_tables"] for e in exs).most_common(8))
    joins = sum(" JOIN " in e["sql"].upper() for e in exs)
    print(f"with JOIN {joins}, GROUP BY {sum('GROUP BY' in e['sql'].upper() for e in exs)}")
    lens = sorted(len(json.dumps(e["messages"])) // 4 for e in exs)
    print("approx tokens median", lens[len(lens) // 2], "p95", lens[int(len(lens) * .95)], "max", lens[-1])
    ex = next(e for e in exs if e["retry"])
    print("\n" + ex["messages"][1]["content"][-1500:] + "\n\n>>> " + ex["answer"])
