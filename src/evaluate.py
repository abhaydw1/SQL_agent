"""
Score the agent on data/benchmark_60.json.

For every question: run the agent, run the reference SQL, and compare the two results.

When is an answer correct? ("execution accuracy": compare results, not SQL text)
  * Same number of rows.
  * Every reference column has a matching column in the answer, by VALUES. Names don't
    matter (total_runs vs SUM(runs)), and extra columns are fine (adding the player name).
  * Numbers are compared after rounding to 1 decimal (58.087 == 58.09).
  * Row order is checked only for ranking questions ("ordered": true).
  * "answer_columns": only those reference columns are required. "Which 5 teams won the most
    Tests?" is answered by the 5 names in order; the win counts weren't asked for.

Metrics
  execution accuracy   correct answers / questions                (the headline number)
  first-try accuracy   correct without any retry
  error rate           first attempt crashed (bad SQL, wrong column, ...)
  recovery rate        of those crashes, how many retries turned into a correct answer
  ran-but-wrong        SQL ran fine, answer wrong: retries can't catch these
  latency              seconds per question (mean / median / p90)
  needed tables sent   the pruner included every table the reference SQL uses (no LLM involved:
                       if a table is missing, the model cannot get it right)

Run:
  python -m src.evaluate --check-gold          # sanity-check the reference SQL only (no LLM)
  python -m src.evaluate                       # full run, ~10-15 min, saves results/*.json
  python -m src.evaluate --no-retry            # same, one attempt per question (what do retries add?)
  python -m src.evaluate --only g05,j14        # a few questions
  python -m src.evaluate --model qwen2.5-coder:7b
  python -m src.evaluate --rescore results/<file>.json   # re-score a saved run after a scorer change (no LLM)
"""

import argparse
import json
import re
import statistics
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import sqlglot
from sqlglot import exp

from src import config
from src.db_executor import connect_readonly, execute_query
from src.llm_client import LLMError, _chat

RESULTS_DIR = config.ROOT_DIR / "results"


# ---------------------------------------------------------------- comparing results
def norm(v):
    """Make equal answers look equal: 58.0869 and 58.09 -> 58.1, 16 and 16.0 -> 16.0."""
    if isinstance(v, (int, float)):
        return round(float(v), 1)
    if isinstance(v, str):
        s = v.strip()
        try:
            return round(float(s), 1)          # numbers that came back as text
        except ValueError:
            return s
    return v


def results_match(gold: list[tuple], pred: list[tuple], ordered: bool,
                  answer_columns: list[int] | None = None) -> bool:
    if answer_columns is not None:
        gold = [tuple(r[i] for i in answer_columns) for r in gold]
    if len(gold) != len(pred):
        return False
    if not gold:
        return True
    G = [tuple(norm(v) for v in r) for r in gold]
    P = [tuple(norm(v) for v in r) for r in pred]
    gcols, pcols = list(zip(*G)), list(zip(*P))
    as_key = (lambda col: list(col)) if ordered else (lambda col: sorted(col, key=repr))
    # Which answer columns hold the same values as each reference column?
    options = [[k for k, pc in enumerate(pcols) if as_key(pc) == as_key(gc)] for gc in gcols]

    def assign(i: int, mapping: list[int]) -> bool:
        """Try each way of pairing reference columns with distinct answer columns."""
        if i == len(gcols):
            projected = [tuple(r[k] for k in mapping) for r in P]
            return projected == G if ordered else Counter(projected) == Counter(G)
        return any(assign(i + 1, mapping + [k]) for k in options[i] if k not in mapping)

    return assign(0, [])


# ---------------------------------------------------------------- benchmark file
def load_benchmark(path: Path = config.BENCHMARK_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_fingerprint(bench: dict, db_path: Path) -> list[str]:
    """Answers depend on the data: warn if the database differs from the one the benchmark was made on."""
    fp = bench.get("data_fingerprint", {})
    if not fp:
        return []
    conn = connect_readonly(db_path)
    now = {"matches": conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0],
           "batting_innings": conn.execute("SELECT COUNT(*) FROM batting_innings").fetchone()[0],
           "max_start_date": conn.execute("SELECT MAX(start_date) FROM matches").fetchone()[0]}
    conn.close()
    return [f"{k}: benchmark expects {fp[k]}, database has {now[k]}" for k in fp if fp[k] != now.get(k)]


def check_gold(bench: dict, db_path: Path) -> int:
    """Run every reference query: it must work, return 1-50 rows, and have no ties that make
    the 'right' top-N ambiguous. Returns the number of problems."""
    problems = 0
    for q in bench["questions"]:
        r = execute_query(q["sql"], db_path, max_rows=config.MAX_FETCH_ROWS)
        issues = []
        if not r.ok:
            issues.append(f"ERROR {r.error}")
        else:
            if not r.rows or all(v is None for row in r.rows for v in row):
                issues.append("empty result")
            if len(r.rows) > config.RESULT_LIMIT:
                issues.append(f"{len(r.rows)} rows > RESULT_LIMIT {config.RESULT_LIMIT}")
            if q["ordered"]:
                issues += tie_issues(q["sql"], r.rows, db_path)
        status = "OK " if not issues else "BAD"
        problems += bool(issues)
        shown = r.rows[:3] if r.ok else []
        print(f"{status} {q['id']} {len(r.rows) if r.ok else '-':>3} rows  {shown}"
              + (f"   <-- {'; '.join(issues)}" if issues else ""))
    print(f"\n{problems} question(s) with problems.")
    return problems


def tie_issues(sql: str, rows: list[tuple], db_path: Path) -> list[str]:
    """Ranking with ties is unfair: equal values can be listed in any order, and with LIMIT the
    cut-off row is arbitrary. The sort value is the last column in our reference queries."""
    issues = []
    keys = [r[-1] for r in rows]
    if len(set(keys)) < len(keys):
        issues.append("tie inside the result")
    tree = sqlglot.parse_one(sql, read="sqlite")
    limit = tree.args.get("limit")
    if limit is not None:
        n = int(limit.expression.this)
        wider = execute_query(tree.limit(n + 1).sql("sqlite"), db_path)
        if wider.ok and len(wider.rows) > n and wider.rows[n][-1] == wider.rows[n - 1][-1]:
            issues.append(f"tie at the LIMIT {n} cut-off")
    return issues


# ---------------------------------------------------------------- discuss checks
def fill_template(token: str, rows: list[tuple]) -> list[str]:
    """{row2col1} -> that value; {row1col2-row2col2} -> the difference. Names also match by surname."""
    cell = lambda r, c: rows[int(r) - 1][int(c) - 1]
    m = re.fullmatch(r"\{row(\d+)col(\d+)-row(\d+)col(\d+)\}", token)
    if m:
        v = cell(m[1], m[2]) - cell(m[3], m[4])
        return [str(int(v)) if float(v).is_integer() else f"{v:.1f}"]
    m = re.fullmatch(r"\{row(\d+)col(\d+)\}", token)
    if m:
        v = cell(m[1], m[2])
        if isinstance(v, str):
            return [v.lower(), v.split()[-1].lower()]
        return [str(int(v)) if float(v).is_integer() else f"{v:.1f}"]
    return [token]


def has_word(text: str, word: str) -> bool:
    return re.search(rf"(?<![\w.]){re.escape(word.lower())}(?![\w])", text) is not None


def tables_in(sql: str) -> set[str]:
    try:
        return {t.name for t in sqlglot.parse_one(sql, read="sqlite").find_all(exp.Table)}
    except sqlglot.errors.ParseError:
        return set()


def score(q: dict, pred_rows: list[tuple] | None, gold_rows: list[tuple]) -> bool:
    return pred_rows is not None and results_match(gold_rows, pred_rows, q["ordered"], q.get("answer_columns"))


def run_discuss_checks(agent, items: list[dict]) -> list[dict]:
    out = []
    for item in items:
        agent.reset()
        setup = agent.ask(item["setup"])
        if not setup.ok:
            out.append({"id": item["id"], "passed": None, "reply": "", "why": "setup query failed"})
            print(f"  {item['id']}  --  setup failed")
            continue
        reply_res = agent.discuss(item["message"])
        reply = re.sub(r"(?<=\d),(?=\d{3})", "", reply_res.reply.lower())      # 1,234 -> 1234
        try:
            expected = [w for tok in item["expect_any"] for w in fill_template(tok, setup.result.rows)]
        except (IndexError, TypeError, ValueError):     # setup answer has a different shape than the reference
            out.append({"id": item["id"], "message": item["message"], "passed": False, "reply": reply_res.reply,
                        "why": "setup answer shape differs from reference"})
            print(f"  {item['id']}  FAIL  setup answer shape differs")
            continue
        hit = any(has_word(reply, w) for w in expected)
        bad = [w for w in item["forbid"] if has_word(reply, w)]
        passed = hit and not bad
        why = "" if passed else (f"said {bad}" if bad else f"none of {expected}")
        out.append({"id": item["id"], "message": item["message"], "passed": passed, "reply": reply_res.reply,
                    "why": why})
        print(f"  {item['id']}  {'PASS' if passed else 'FAIL'}  {item['message']!r} -> {reply_res.reply[:110]!r}")
    return out


# ---------------------------------------------------------------- main run
def warm_up():
    """Load the model into GPU memory first, so the first question isn't charged the load time."""
    try:
        _chat([{"role": "user", "content": "Say OK."}], 0.0, max_tokens=2)
    except LLMError as e:
        raise SystemExit(f"Ollama is not ready: {e}")


def evaluate(bench: dict, db_path: Path, only: set[str] | None, with_discuss: bool) -> dict:
    from src.agent_loop import SQLAgent             # imported here so --check-gold needs no model

    agent = SQLAgent(db_path)
    questions = [q for q in bench["questions"] if not only or q["id"] in only]
    rows = []
    print(f"Running {len(questions)} question(s) with {config.MODEL_NAME}, "
          f"max {config.MAX_RETRIES + 1} attempt(s) each\n")
    for i, q in enumerate(questions, 1):
        agent.reset()                               # every question starts a fresh conversation
        gold = execute_query(q["sql"], db_path, max_rows=config.MAX_FETCH_ROWS)
        sent = set(agent.pruner.prune(q["question"]).tables)
        missing = sorted(tables_in(q["sql"]) - sent)
        r = agent.ask(q["question"])
        correct = score(q, r.result.rows if r.ok and r.result else None, gold.rows)
        first_stage = r.attempts[0].stage if r.attempts else "llm"
        rows.append({
            "id": q["id"], "category": q["category"], "difficulty": q["difficulty"],
            "question": q["question"], "correct": correct,
            "first_try_correct": correct and len(r.attempts) == 1,
            "first_attempt_error": first_stage in ("llm", "validation", "execution"),
            "ran": r.ok, "attempts": len(r.attempts), "seconds": round(r.seconds, 2),
            "tables_missing": missing,
            "gold_sql": q["sql"], "pred_sql": r.sql,
            "gold_rows": [list(x) for x in gold.rows[:5]],
            "pred_rows": [list(x) for x in r.result.rows[:5]] if r.ok and r.result else None,
            "last_error": None if r.ok else r.summary,
        })
        mark = "OK  " if correct else ("WRONG" if r.ok else "FAIL ")
        print(f"[{i:>2}/{len(questions)}] {q['id']} {mark} {r.seconds:5.1f}s  "
              f"{len(r.attempts)} attempt(s)  {q['question'][:70]}")

    discuss = []
    if with_discuss and bench.get("discuss_checks") and not only:
        print("\n#discuss follow-ups:")
        discuss = run_discuss_checks(agent, bench["discuss_checks"]["items"])
    return {"rows": rows, "discuss": discuss}


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "-"


def summarize(rows: list[dict], discuss: list[dict]) -> dict:
    n = len(rows)
    errored = [r for r in rows if r["first_attempt_error"]]
    secs = sorted(r["seconds"] for r in rows)
    summary = {
        "execution_accuracy": pct(sum(r["correct"] for r in rows), n),
        "first_try_accuracy": pct(sum(r["first_try_correct"] for r in rows), n),
        "first_attempt_error_rate": pct(len(errored), n),
        "retry_recovery_rate": pct(sum(r["correct"] for r in errored), len(errored)),
        "ran_but_wrong": pct(sum(r["ran"] and not r["correct"] for r in rows), n),
        "no_answer": pct(sum(not r["ran"] for r in rows), n),
        "needed_tables_sent": pct(sum(not r.get("tables_missing") for r in rows), n),
        "latency_s": {"mean": round(statistics.mean(secs), 1), "median": round(statistics.median(secs), 1),
                      "p90": round(secs[min(n - 1, int(0.9 * n))], 1)} if secs else {},
        "by_category": {}, "by_difficulty": {},
    }
    for key, field in (("by_category", "category"), ("by_difficulty", "difficulty")):
        for value in dict.fromkeys(r[field] for r in rows):
            group = [r for r in rows if r[field] == value]
            summary[key][value] = pct(sum(r["correct"] for r in group), len(group))
    scored = [d for d in discuss if d["passed"] is not None]
    if discuss:
        summary["discuss_keyword_checks"] = pct(sum(d["passed"] for d in scored), len(scored))
    return summary


def print_summary(s: dict):
    print("\n" + "=" * 60)
    print(f"Execution accuracy     {s['execution_accuracy']}")
    print(f"  first try            {s['first_try_accuracy']}")
    print(f"First attempt errored  {s['first_attempt_error_rate']}")
    print(f"  recovered by retries {s['retry_recovery_rate']}")
    print(f"Ran but wrong          {s['ran_but_wrong']}")
    print(f"No answer at all       {s['no_answer']}")
    print(f"Needed tables sent     {s['needed_tables_sent']}")
    lat = s["latency_s"]
    if lat:
        print(f"Latency (s)            mean {lat['mean']}, median {lat['median']}, p90 {lat['p90']}")
    print("By category            " + ", ".join(f"{k} {v}" for k, v in s["by_category"].items()))
    print("By difficulty          " + ", ".join(f"{k} {v}" for k, v in s["by_difficulty"].items()))
    if "discuss_keyword_checks" in s:
        print(f"#discuss checks        {s['discuss_keyword_checks']}")
    print("=" * 60)


def rescore(path: Path, bench: dict, db_path: Path) -> Path:
    """Re-run the saved SQL of an earlier run and score it with the current benchmark and scorer."""
    from src.agent_loop import SQLAgent
    pruner = SQLAgent(db_path).pruner
    saved = json.loads(path.read_text(encoding="utf-8"))
    by_id = {q["id"]: q for q in bench["questions"]}
    for row in saved["questions"]:
        q = by_id[row["id"]]
        gold = execute_query(q["sql"], db_path, max_rows=config.MAX_FETCH_ROWS)
        pred = execute_query(row["pred_sql"], db_path) if row["pred_sql"] else None
        before = row["correct"]
        row["correct"] = score(q, pred.rows if pred and pred.ok else None, gold.rows)
        row["first_try_correct"] = row["correct"] and row["attempts"] == 1
        row["tables_missing"] = sorted(tables_in(q["sql"]) - set(pruner.prune(q["question"]).tables))
        if before != row["correct"]:
            print(f"  {row['id']}: {'wrong -> correct' if row['correct'] else 'correct -> wrong'}")
    saved["summary"] = summarize(saved["questions"], saved.get("discuss", []))
    print_summary(saved["summary"])
    out = path.with_name(path.stem.replace("_rescored", "") + "_rescored.json")
    out.write_text(json.dumps(saved, indent=2, default=str), encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description="Score the agent on the benchmark.")
    parser.add_argument("--check-gold", action="store_true", help="only validate the reference SQL")
    parser.add_argument("--only", help="comma-separated question ids, e.g. g05,j14")
    parser.add_argument("--no-retry", action="store_true", help="one attempt per question")
    parser.add_argument("--model", help=f"Ollama model (default {config.MODEL_NAME})")
    parser.add_argument("--no-discuss", action="store_true", help="skip the #discuss follow-up checks")
    parser.add_argument("--db", type=Path, default=config.DB_PATH)
    parser.add_argument("--bench", type=Path, default=config.BENCHMARK_PATH, help="benchmark JSON (default the cricket 60)")
    parser.add_argument("--rescore", type=Path, help="re-score a saved results file (no LLM)")
    args = parser.parse_args()

    bench = load_benchmark(args.bench)
    drift = check_fingerprint(bench, args.db)
    if drift:
        print("WARNING: the database is not the one this benchmark was made on:\n  " + "\n  ".join(drift))
    if args.check_gold:
        raise SystemExit(1 if check_gold(bench, args.db) else 0)
    if args.rescore:
        out = rescore(args.rescore, bench, args.db)
        print(f"Saved {out}")
        return

    if args.model:
        config.MODEL_NAME = args.model
    if args.no_retry:
        config.MAX_RETRIES = 0
    warm_up()
    only = set(args.only.split(",")) if args.only else None
    run = evaluate(bench, args.db, only, with_discuss=not args.no_discuss)
    summary = summarize(run["rows"], run["discuss"])
    print_summary(summary)

    RESULTS_DIR.mkdir(exist_ok=True)
    tag = config.MODEL_NAME.replace(":", "-").replace("/", "-") + ("_noretry" if args.no_retry else "")
    if args.bench != config.BENCHMARK_PATH:
        tag = f"{args.bench.stem}_{tag}"
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d_%H%M}_{tag}{'_partial' if only else ''}.json"
    out.write_text(json.dumps({"model": config.MODEL_NAME, "max_retries": config.MAX_RETRIES,
                               "summary": summary, "questions": run["rows"], "discuss": run["discuss"]},
                              indent=2, default=str), encoding="utf-8")
    print(f"Saved {out.relative_to(config.ROOT_DIR)}")


if __name__ == "__main__":
    main()
