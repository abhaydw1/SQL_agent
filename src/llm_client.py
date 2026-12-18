"""
Ask the local LLM (Ollama) to write SQL, and get back validated JSON.

  * The prompt = fixed rules (SYSTEM_PROMPT) + pruned schema + question,
    plus optional recent conversation and failed attempts (used by the retry loop).
  * Ollama "structured output": we pass the JSON schema of SQLResponse in the
    `format` field, so the model must answer as {"reasoning": ..., "sql": ...}.
  * Pydantic validates the answer; anything malformed raises LLMError.
  * Two plain-text calls for talking back (no JSON format):
      discuss()        -> answer a message in words (#discuss), e.g. "was that for ODIs or all?"
      explain_result() -> describe a query's result in words (#both)

Run directly to try one question end to end:  python -m src.llm_client
"""

import time
from dataclasses import dataclass

import requests
from pydantic import BaseModel, Field, ValidationError

from src import config

# Rules written once by us and sent with every question. Kept generic on purpose:
# nothing here is cricket-specific, so the same prompt works on any uploaded data.
SYSTEM_PROMPT = """You are an expert SQLite analyst. Write ONE SQLite SELECT query that answers the question.

Rules:
- Use only the tables and columns in the schema. Never invent names.
- When a column lists its allowed values, use those exact spellings.
- Return names (people, teams, places), not just ids: join to the table that holds the name.
- Division: multiply by 1.0 first (SUM(a) * 1.0 / SUM(b)) so decimals are kept, and use NULLIF(x, 0) to avoid dividing by zero.
- Ranking: decide whether higher or lower is better. For "per" ratios where a smaller number is better, sort ascending.
- Dates are stored as 'YYYY-MM-DD' text. "after 2022" means date >= '2023-01-01'.
- For rankings and rates over many rows, add a sensible minimum (e.g. HAVING COUNT(*) >= 10) so one-off flukes do not top the list.
- Use LIMIT only when the question asks for a specific number (e.g. "top 5").
- For "which / who / top N" questions, SELECT the name AND the value it is ranked by (e.g. name, SUM(runs)).
- Conditions on totals ("at least 5000 runs", "more than 10 wins") go in HAVING on the aggregate, never in WHERE on single rows.
- If the same thing can appear in either of two columns (e.g. team1_id / team2_id, home / away), match both columns with OR, and count each row once.
- Read-only: never write INSERT, UPDATE, DELETE, DROP, or any other statement that changes data.

Answer in JSON with "reasoning" (1-3 short sentences: tables, joins, filters) and "sql"."""


# For #discuss: talk about the data and the conversation, without writing a new query.
DISCUSS_PROMPT = """You are a helpful data assistant talking with a user about their SQLite database.
You can see the schema and the recent conversation: earlier questions, the SQL that ran, and the first rows of each result.

- Answer in plain English, in at most 5 short sentences. No SQL unless the user asks to see some.
- When asked about an earlier answer, use its "Filters" and "Not filtered" lines: they are exact.
  If a column is under "Not filtered", the answer included ALL its values (e.g. all formats).
- When comparing rows, do the arithmetic from the numbers shown (e.g. "11 vs 7, ahead by 4").
- Only state numbers that appear in the conversation. Never make up results.
- If the user wants new numbers, say what query you would run and tell them to ask again with #sqlcode.
- If the message is unclear, ask one short clarifying question."""

# For #both: turn a query result into a short answer.
EXPLAIN_PROMPT = """You explain the result of a SQL query to a non-technical user.

- First sentence: the direct answer to the question, using the numbers in the result.
- Second sentence: what was counted, from the "Filters" line, and anything important under "Not filtered"
  (e.g. "This covers all formats: Test, ODI and T20I").
- Only use numbers that appear in the result. If the result looks wrong for the question, say so plainly.
- Plain English. Never explain SQL keywords (GROUP BY, ORDER BY, LIMIT). At most 3 sentences."""


class SQLResponse(BaseModel):
    reasoning: str = Field(description="1-3 short sentences: which tables, joins and filters to use")
    sql: str = Field(description="exactly one SQLite SELECT query")


class LLMError(Exception):
    """The model could not be reached, or its answer was not valid JSON of the right shape."""


@dataclass
class LLMResult:
    response: SQLResponse
    raw: str                  # exactly what the model returned
    prompt_tokens: int
    output_tokens: int
    elapsed_s: float
    context_full: bool        # True if the prompt nearly filled NUM_CTX (Ollama silently cuts the start)


def render_history(history: list[tuple[str, str]]) -> str:
    """history items: (question, sql) for query turns; (question, "Reply: ...") for #discuss turns."""
    lines = []
    for q, s in history:
        lines.append(f"Q: {q}\n{s}" if s.startswith("Reply:") else f"Q: {q}\nSQL: {s}")
    return "\n\n".join(lines)


def build_messages(question: str, schema_text: str,
                   history: list[tuple[str, str]] | None = None,
                   failed_attempts: list[tuple[str, str]] | None = None) -> list[dict]:
    """
    history:         recent (question, sql) pairs, so follow-ups like "now only ODIs" work
    failed_attempts: (sql, error) pairs from earlier tries at THIS question
    """
    parts = [f"### Database schema\n{schema_text}"]
    if history:
        parts.append("### Earlier in this conversation\n" + render_history(history))
    parts.append(f"### Question\n{question}")
    if failed_attempts:
        lines = [f"SQL: {s}\nError: {e}" for s, e in failed_attempts]
        parts.append("### Your previous attempts failed\n" + "\n\n".join(lines) +
                     "\n\nFix the problem and write a different, corrected query.")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def generate_sql(question: str, schema_text: str,
                 history: list[tuple[str, str]] | None = None,
                 failed_attempts: list[tuple[str, str]] | None = None,
                 temperature: float = config.TEMPERATURE) -> LLMResult:
    start = time.perf_counter()
    data = _chat(build_messages(question, schema_text, history, failed_attempts), temperature,
                 fmt=SQLResponse.model_json_schema())      # forces JSON of this exact shape
    raw = data["message"]["content"]
    try:
        parsed = SQLResponse.model_validate_json(raw)
    except ValidationError as e:
        raise LLMError(f"Model output was not valid JSON of the expected shape: {e.errors()[0]['msg']}. "
                       f"Raw output: {raw[:200]}") from None

    prompt_tokens = data.get("prompt_eval_count", 0)
    return LLMResult(
        response=parsed,
        raw=raw,
        prompt_tokens=prompt_tokens,
        output_tokens=data.get("eval_count", 0),
        elapsed_s=time.perf_counter() - start,
        context_full=prompt_tokens >= config.NUM_CTX - 64,
    )


def _chat(messages: list[dict], temperature: float, fmt: dict | None = None,
          max_tokens: int | None = None) -> dict:
    """One call to Ollama's /api/chat. fmt = JSON schema to force, or None for free text."""
    options = {"temperature": temperature, "num_ctx": config.NUM_CTX, "seed": config.SEED}
    if max_tokens:
        options["num_predict"] = max_tokens
    payload = {"model": config.MODEL_NAME, "messages": messages, "stream": False, "options": options}
    if fmt:
        payload["format"] = fmt
    try:
        r = requests.post(f"{config.OLLAMA_URL}/api/chat", json=payload, timeout=config.REQUEST_TIMEOUT_S)
        r.raise_for_status()
    except requests.ConnectionError:
        raise LLMError(f"Cannot reach Ollama at {config.OLLAMA_URL}. Is Ollama running?") from None
    except requests.Timeout:
        raise LLMError(f"Ollama did not answer within {config.REQUEST_TIMEOUT_S}s.") from None
    except requests.HTTPError as e:
        raise LLMError(f"Ollama returned an error: {e} {r.text[:200]}") from None
    return r.json()


def discuss(message: str, schema_text: str, history: list[tuple[str, str]]) -> str:
    """#discuss: a reply in words about the data or the earlier answers. No query is run."""
    parts = [f"### Database schema\n{schema_text}"]
    if history:
        parts.append("### Earlier in this conversation\n" + render_history(history))
    else:
        parts.append("### Earlier in this conversation\n(nothing yet)")
    last_query = next((s for _, s in reversed(history) if not s.startswith("Reply:")), None)
    facts = [line for line in (last_query or "").splitlines()
             if line.startswith(("Filters:", "Group filters:", "Not filtered:"))]
    if facts:
        # Repeated right above the message: a small model weighs nearby text most
        # ("this" / "that" in the message almost always means the last query).
        parts.append("### Facts about the last query (exact, read from its SQL)\n" + "\n".join(facts) +
                     "\nA column under 'Not filtered' means the result includes ALL of its values.")
    parts.append(f"### User's message\n{message}")
    messages = [{"role": "system", "content": DISCUSS_PROMPT},
                {"role": "user", "content": "\n\n".join(parts)}]
    return _chat(messages, config.TEMPERATURE, max_tokens=config.REPLY_MAX_TOKENS)["message"]["content"].strip()


def explain_result(question: str, sql: str, facts: str, result_text: str) -> str:
    """#both: describe a query's result in plain words. facts = filters read from the SQL by code."""
    content = (f"### Question\n{question}\n\n### SQL that ran\n{sql}\n\n### What the SQL counted\n{facts}"
               f"\n\n### Result\n{result_text}")
    messages = [{"role": "system", "content": EXPLAIN_PROMPT}, {"role": "user", "content": content}]
    return _chat(messages, config.TEMPERATURE, max_tokens=config.REPLY_MAX_TOKENS)["message"]["content"].strip()


# ---------------------------------------------------------------------- demo
if __name__ == "__main__":
    from src.ast_validator import validate_sql
    from src.db_executor import execute_query
    from src.schema_pruner import SchemaPruner

    pruner = SchemaPruner()
    questions = [
        "Rank players by balls per six in ODIs after 2022",
        "Which team won the most Test matches since 2015?",
        "Who has taken the most wickets in T20Is?",
    ]
    for q in questions:
        print("=" * 90)
        print(f"Q: {q}")
        schema = pruner.prune(q)
        print(f"Tables sent: {', '.join(schema.tables)}")
        llm = generate_sql(q, schema.text)
        print(f"Model ({llm.elapsed_s:.1f}s, {llm.prompt_tokens} prompt tokens"
              f"{', CONTEXT FULL' if llm.context_full else ''}):")
        print(f"  reasoning: {llm.response.reasoning}")
        print(f"  sql:       {llm.response.sql}")
        check = validate_sql(llm.response.sql)
        if not check.ok:
            print(f"  BLOCKED by validator: {check.error}")
            continue
        result = execute_query(check.sql)
        if result.ok:
            print(result.to_dataframe().head(5).to_string(index=False))
        else:
            print(f"  DB ERROR: {result.error}")
