"""
The agent: question in, answer out, fixing its own mistakes along the way.

    question -> prune schema -> LLM writes SQL -> validate -> execute -> answer
                                   ^                                  |
                                   +---- error + hint (retry) <-------+

  * Up to 1 + MAX_RETRIES attempts. Every failure (bad JSON, unsafe SQL, SQLite
    error, suspicious empty result) is sent back to the model with its SQL.
  * Deterministic hints: for "no such column: b.format" we look up which table
    really has `format` and tell the model, adding that table to the schema if
    the pruner left it out.
  * A set() of tried queries stops the model from repeating the same mistake.
  * The last HISTORY_TURNS turns (question, SQL, first result rows) are kept for
    follow-ups like "now only for India".
  * The user picks the kind of reply with a tag (no guessing by the model):
        #sqlcode  write and run a query, show the table (the default with no tag)
        #discuss  answer in words about the data or earlier answers; no new query
        #both     run the query, then explain the result in words

Run it:
    python -m src.agent_loop                 # interactive: type questions
    python -m src.agent_loop --demo          # the 3 questions from step 4
    python -m src.agent_loop "your question"
    python -m src.agent_loop --db data/uploads/my_data.db
"""

import argparse
import difflib
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import sqlglot
from sqlglot import exp

from src import config
from src.ast_validator import validate_sql
from src.db_executor import ExecutionResult, execute_query
from src.llm_client import LLMError, discuss, explain_result, generate_sql
from src.schema_pruner import SchemaPruner

EMPTY_RESULT_FEEDBACK = (
    "The query ran but matched no rows (empty, or only NULL). Check that text filters use the exact "
    "values listed in the schema (names may be stored differently, see 'Values mentioned in the "
    "question'), and that each filter is on the table that actually has that column."
)


MODES = {"sqlcode": "sqlcode", "sql": "sqlcode", "discuss": "discuss", "both": "both"}
DEFAULT_MODE = "sqlcode"


def parse_mode(message: str) -> tuple[str, str]:
    """'#discuss was that for ODIs?' -> ('discuss', 'was that for ODIs?'). No tag -> the default mode."""
    mode = DEFAULT_MODE
    m = re.search(r"#\s*(sqlcode|sql|discuss|both)\b", message, re.IGNORECASE)
    if m:
        mode = MODES[m.group(1).lower()]
        message = (message[:m.start()] + message[m.end():])
    return mode, " ".join(message.split())


@dataclass
class Attempt:
    number: int
    sql: str | None
    stage: str            # where it ended: 'llm', 'repeat', 'validation', 'execution', 'empty', 'ok'
    error: str | None
    reasoning: str = ""
    seconds: float = 0.0


@dataclass
class AgentResult:
    question: str
    ok: bool
    sql: str | None                       # final SQL that ran
    result: ExecutionResult | None
    summary: str
    tables: list[str] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)
    seconds: float = 0.0
    mode: str = DEFAULT_MODE
    reply: str = ""                       # answer in words (#discuss, #both)

    @property
    def recovered(self) -> bool:
        """Succeeded, but not on the first try (the 'error recovery' metric)."""
        return self.ok and len(self.attempts) > 1


class SQLAgent:
    def __init__(self, db_path: Path = config.DB_PATH):
        self.db_path = db_path
        self.pruner = SchemaPruner(db_path)
        # (question, "SQL + first result rows") for query turns, (question, "Reply: ...") for #discuss
        self.history: deque[tuple[str, str]] = deque(maxlen=config.HISTORY_TURNS)
        self.all_columns = sorted({c for t in self.pruner.tables.values() for c in t.columns})

    def reset(self):
        """Forget the conversation (start a fresh topic)."""
        self.history.clear()

    # ------------------------------------------------------------------ hints
    def missing_names(self, result: ExecutionResult, query_tables: list[str]) -> str | None:
        """Answer is only ids (e.g. albumid 141)? Hint which table holds the name, with the JOIN."""
        if not result.rows or any(isinstance(v, str) for v in result.rows[0]):
            return None
        tables = self.pruner.tables.values()
        points_to = {c.lower(): ref for t in tables for c, ref, _ in t.foreign_keys}       # winner_id -> teams
        points_to.update({t.primary_key.lower(): t.name for t in tables if t.primary_key})  # albumid -> album
        tips = []
        for col in result.columns:
            target = points_to.get(col.lower())
            label = target and next((x for x in self.pruner.tables[target].columns if x.lower() in ("name", "title")), None)
            if label:
                join = self.join_clause(query_tables, target) if target not in query_tables else None
                tips.append(f"{col} is an id: also SELECT {target}.{label}" + (f" ({join})" if join else ""))
        return ("The answer shows only ids. " + "; ".join(tips) + ". Keep the counts too.") if tips else None

    def join_clause(self, from_tables: list[str], target: str) -> str | None:
        """The exact JOIN that connects `target` to one of the query's tables, from the foreign keys."""
        for t in from_tables:
            for col, ref, ref_col in self.pruner.tables[t].foreign_keys if t in self.pruner.tables else []:
                if ref == target:
                    return f"JOIN {target} ON {target}.{ref_col} = {t}.{col}"
            for col, ref, ref_col in self.pruner.tables[target].foreign_keys:
                if ref == t:
                    return f"JOIN {target} ON {target}.{col} = {t}.{ref_col}"
        return None

    def explain_error(self, error: str, query_tables: list[str] | None = None,
                      sql: str = "") -> tuple[str, list[str]]:
        """Turn a SQLite error into a precise hint. Returns (hint, tables to add to the schema)."""
        query_tables = query_tables or []
        m = re.search(r"no such column: (?:\w+\.)?(\w+)", error)
        if m:
            col = m.group(1)
            if re.search(rf"\bAS\s+{re.escape(col)}\b", sql, re.IGNORECASE):
                # The model's own SELECT alias, used where SQLite can't see it (WHERE, OVER(...)).
                return (f"'{col}' is a name you created with AS in SELECT. SQLite cannot use it in WHERE "
                        f"or inside OVER(...), and COUNT/SUM cannot go in WHERE (use HAVING). "
                        f"Write the full expression there instead, or compute it in a WITH query first "
                        f"and filter or rank in the outer query.", [])
            owners = [t for t, info in self.pruner.tables.items() if col in info.columns]
            if owners:
                hint = f"Column '{col}' exists only in: {', '.join(owners)}."
                missing = [o for o in owners if o not in query_tables]
                if missing and len(owners) == 1:
                    join = self.join_clause(query_tables, missing[0])
                    if join:
                        hint += f" Add this join: {join} and use {missing[0]}.{col}."
                elif not missing:
                    hint += f" Refer to it with the right table name or alias, e.g. {owners[0]}.{col}."
                return hint, owners
            similar = difflib.get_close_matches(col, self.all_columns, n=3)
            return (f"There is no column named '{col}' in any table. "
                    f"Similar columns: {', '.join(similar) or 'none'}.", [])
        m = re.search(r"no such table: (\w+)", error)
        if m:
            similar = difflib.get_close_matches(m.group(1), list(self.pruner.tables), n=3)
            return (f"There is no table '{m.group(1)}'. Similar tables: {', '.join(similar) or 'none'}. "
                    f"All tables: {', '.join(self.pruner.tables)}.", similar)
        if "ambiguous column name" in error:
            return "Prefix every column with its table alias (e.g. m.match_id).", []
        return "", []

    # ---------------------------------------------------------- query facts
    def describe_sql(self, sql: str, tables: list[str]) -> str:
        """Facts about a query, read from its syntax tree by code (the 3B model misreads raw SQL):
            Filters: runs BETWEEN 90 AND 99; is_out = 1
            Not filtered: matches.format, so it includes all of 'ODI', 'T20I', 'Test'
        """
        try:
            tree = sqlglot.parse_one(sql, read="sqlite")
        except sqlglot.errors.ParseError:
            return ""
        lines, filtered_cols = [], set()
        for label, node_type in (("Filters", exp.Where), ("Group filters", exp.Having)):
            conds = []
            for node in tree.find_all(node_type):
                cond = node.this
                conds += [c.sql("sqlite") for c in (cond.flatten() if isinstance(cond, exp.And) else [cond])]
                filtered_cols |= {c.name.lower() for c in node.find_all(exp.Column)}
            if conds or label == "Filters":
                lines.append(f"{label}: {'; '.join(conds) if conds else 'none, every row counted'}")
        unfiltered = []
        for t in tables:
            for col, values in self.pruner.tables[t].categories.items():
                if col.lower() in filtered_cols:
                    continue
                shown = ", ".join(f"'{v}'" for v in values) if len(values) <= 6 else f"{len(values)} values"
                unfiltered.append(f"{t}.{col} (includes all: {shown})")
        if unfiltered:
            lines.append("Not filtered: " + "; ".join(unfiltered))
        return "\n".join(lines)

    # ------------------------------------------------------------------- chat
    def chat(self, message: str) -> AgentResult:
        """Entry point for a user message: read the #tag, then query, discuss, or both."""
        mode, text = parse_mode(message)
        if not text:
            return AgentResult(message, False, None, None, "Type a question after the tag.", mode=mode)
        if mode == "discuss":
            return self.discuss(text)
        result = self.ask(text)
        result.mode = mode
        if mode == "both" and result.ok:
            try:
                facts = self.describe_sql(result.sql, result.tables)
                result.reply = explain_result(text, result.sql, facts, preview(result.result, 10))
            except LLMError as e:
                result.reply = f"(Could not explain the result: {e})"
        return result

    def discuss(self, message: str) -> AgentResult:
        """Answer in words using the schema and recent turns. Runs no SQL."""
        start = time.perf_counter()
        history = list(self.history)
        schema = self.pruner.prune(" ".join([q for q, _ in history] + [message]), focus=message)
        try:
            # Plain schema without "Values mentioned in the question": for "was this for ODI or all?"
            # that line (format = 'ODI') pushed the model to answer "ODI".
            reply = discuss(message, self.pruner.render(list(schema.tables)), history)
        except LLMError as e:
            return AgentResult(message, False, None, None, str(e), list(schema.tables),
                               seconds=time.perf_counter() - start, mode="discuss")
        self.history.append((message, f"Reply: {reply}"))
        return AgentResult(message, True, None, None, reply, list(schema.tables),
                           seconds=time.perf_counter() - start, mode="discuss", reply=reply)

    # -------------------------------------------------------------------- ask
    def ask(self, question: str) -> AgentResult:
        """The query pipeline (#sqlcode). The benchmark calls this directly."""
        start = time.perf_counter()
        history = list(self.history)

        # Prune with recent questions too, so follow-ups keep the tables they rely on.
        prune_text = " ".join([q for q, _ in history] + [question])
        schema = self.pruner.prune(prune_text, focus=question)
        tables, schema_text = list(schema.tables), schema.text
        llm_question = schema.question           # names resolved, e.g. "Rohit Sharma [players.name = 'RG Sharma', ...]"

        attempts: list[Attempt] = []
        failed: list[tuple[str, str]] = []      # (sql, error) shown to the model on retry
        tried: set[str] = set()                 # normalised SQL already attempted
        fallback: tuple[str, ExecutionResult] | None = None   # an empty-but-valid result, kept just in case

        asked_names = False                     # step 6 runs at most once
        repeats = 0                             # how often the model re-sent an already-failed query
        for number in range(1, config.MAX_RETRIES + 2):
            t0 = time.perf_counter()
            # First try: deterministic. Retries: a little randomness, more each time it repeats itself.
            temperature = config.TEMPERATURE if number == 1 else config.RETRY_TEMPERATURE + 0.3 * repeats

            def record(sql, stage, error, reasoning=""):
                attempts.append(Attempt(number, sql, stage, error, reasoning, time.perf_counter() - t0))

            # 1. Ask the model
            try:
                llm = generate_sql(llm_question, schema_text, history, failed, temperature)
            except LLMError as e:
                record(None, "llm", str(e))
                if "Cannot reach Ollama" in str(e):
                    break                        # retrying won't help
                failed.append(("(no valid answer)", str(e)))
                continue
            sql, reasoning = llm.response.sql.strip(), llm.response.reasoning

            # 2. Same query as before? Don't waste a database call on it.
            key = " ".join(sql.lower().rstrip(";").split())
            if key in tried:
                repeats += 1
                record(sql, "repeat", "Same query as an earlier failed attempt.", reasoning)
                continue                         # don't add it to `failed` again: the original error is already there
            tried.add(key)

            # 3. Safety check
            check = validate_sql(sql)
            if not check.ok:
                record(sql, "validation", check.error, reasoning)
                failed.append((sql, check.error))
                continue

            # 4. Run it
            result = execute_query(check.sql, self.db_path)
            if not result.ok:
                hint, extra = self.explain_error(result.error, check.tables, check.sql)
                missing = [t for t in extra if t not in tables]
                if missing:                      # the pruner missed a table: add it for the retry
                    tables += missing
                    schema_text = self.pruner.render(tables, schema.value_hints)
                message = f"{result.error}. {hint}".strip(". ") if hint else result.error
                record(sql, "execution", message, reasoning)
                failed.append((sql, message))
                continue

            # 5. Ran fine but returned nothing: often a misspelt filter value. Retry once.
            if is_empty(result) and fallback is None and number <= config.MAX_RETRIES:
                fallback = (check.sql, result)
                record(sql, "empty", EMPTY_RESULT_FEEDBACK, reasoning)
                failed.append((sql, EMPTY_RESULT_FEEDBACK))
                continue

            # 6. Only ids, no names (e.g. "albumid 141")? Ask once for the name; keep this answer as backup.
            if not asked_names and number <= config.MAX_RETRIES and (names_hint := self.missing_names(result, check.tables)):
                asked_names = True
                fallback = (check.sql, result)
                record(sql, "ids_only", names_hint, reasoning)
                failed.append((sql, names_hint))
                continue

            record(sql, "ok", None, reasoning)
            return self._finish(question, True, check.sql, result, tables, attempts, start)

        if fallback:                             # nothing better than the empty result
            return self._finish(question, True, fallback[0], fallback[1], tables, attempts, start)
        return self._finish(question, False, None, None, tables, attempts, start)

    def _finish(self, question, ok, sql, result, tables, attempts, start) -> AgentResult:
        if ok:
            facts = self.describe_sql(sql, tables)
            self.history.append((question, f"{sql}\n{facts}\n"
                                           f"Result (first rows):\n{preview(result, config.HISTORY_RESULT_ROWS)}"))
            summary = summarize(result)
        else:
            last = attempts[-1].error if attempts else "unknown error"
            summary = f"Could not answer after {len(attempts)} attempt(s). Last error: {last}"
        return AgentResult(question, ok, sql, result, summary, tables, attempts,
                           time.perf_counter() - start)


def is_empty(result: ExecutionResult) -> bool:
    """No rows, or only NULLs. SUM()/MAX() over zero matching rows return one row of NULL."""
    return all(v is None for row in result.rows for v in row)


def preview(result: ExecutionResult, n: int) -> str:
    """First n rows as a small text table, for the model to read."""
    if is_empty(result):
        return "(no rows)"
    df = result.to_dataframe()
    text = df.head(n).to_string(index=False)
    if len(df) > n:
        text += f"\n... {len(df)}{'+' if result.truncated else ''} rows in total"
    return text


def summarize(result: ExecutionResult) -> str:
    """A short plain-English line about the result (no extra LLM call)."""
    if is_empty(result):
        return "The query ran but no rows matched."
    if len(result.rows) == 1 and len(result.columns) == 1:
        return f"Answer: {result.rows[0][0]}"
    top = ", ".join(f"{c} = {v}" for c, v in zip(result.columns, result.rows[0]))
    more = " (more rows exist)" if result.truncated else ""
    return f"{len(result.rows)} row(s){more}. Top row: {top}"


# ---------------------------------------------------------------------- CLI
def print_result(r: AgentResult):
    if r.mode == "discuss":
        print(f"\n[#discuss] {r.question}")
        print(f"=> {r.reply or r.summary}  [{r.seconds:.1f}s]")
        return
    print(f"\n[#{r.mode}] Q: {r.question}")
    print(f"Tables: {', '.join(r.tables)}")
    for a in r.attempts:
        status = "OK" if a.stage == "ok" else f"FAILED at {a.stage}"
        print(f"  attempt {a.number} ({a.seconds:.1f}s): {status}")
        if a.sql:
            print(f"    sql:   {a.sql}")
        if a.error:
            print(f"    error: {a.error}")
    if r.ok:
        print(r.result.to_dataframe().head(10).to_string(index=False))
    print(f"=> {r.summary}  [{r.seconds:.1f}s total{', recovered after retry' if r.recovered else ''}]")
    if r.reply:
        print(f"\nIn words: {r.reply}")


def main():
    parser = argparse.ArgumentParser(description="Ask a SQLite database questions in English.")
    parser.add_argument("question", nargs="*", help="a question; leave empty for interactive mode")
    parser.add_argument("--demo", action="store_true", help="run the three step-4 questions")
    parser.add_argument("--db", type=Path, default=config.DB_PATH,
                        help="database to query (default: the cricket sample; uploads: data/uploads/*.db)")
    args = parser.parse_args()

    agent = SQLAgent(args.db)
    if args.demo:
        for q in ["Rank players by balls per six in ODIs after 2022",
                  "Which team won the most Test matches since 2015?",
                  "Who has taken the most wickets in T20Is?"]:
            agent.reset()
            print_result(agent.ask(q))
        return
    if args.question:
        print_result(agent.chat(" ".join(args.question)))
        return

    print("Ask a question. Start or end it with a tag:\n"
          "  #sqlcode  query + table (default)   #discuss  talk, no query   #both  query + explanation\n"
          "Type 'new' to start a fresh topic, 'exit' to quit.")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit"}:
            break
        if q.lower() == "new":
            agent.reset()
            print("(conversation cleared)")
            continue
        if q:
            print_result(agent.chat(q))


if __name__ == "__main__":
    main()
