"""
Pick the tables a question needs and turn them into schema text for the LLM prompt.

Steps:
  1. Load the schema once (SQLAlchemy): columns, primary keys, foreign keys,
     sample rows, and the distinct values of small text columns.
  2. Score each table against the question words:
       table name match              +3   ("matches" -> matches)
       partial table name match      +1   ("matches" -> match_players)
       exact column name match       +2   ("balls" -> batting_innings.balls)
       partial column name match     +1   ("balls" -> bowling_innings.balls_bowled)
       stored value match            +2   ("ODIs" -> matches.format = 'ODI')
       name match (big name columns) +2   ("Rohit Sharma" -> players.name = 'RG Sharma',
                                           ranked by how often each namesake appears in the data)
  3. Keep the strongest tables, add the tables they point to by foreign key
     (1 hop, e.g. player names), and add bridge tables so everything can be joined.
  4. Render CREATE TABLE text + listed values + sample rows for the prompt.

Run directly to try it:  python -m src.schema_pruner
"""

import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import create_engine, inspect, text

from src import config
from src.db_executor import connect_readonly

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "by", "with", "and", "or", "is", "are",
    "was", "were", "be", "who", "what", "which", "when", "where", "how", "many", "much", "most",
    "least", "top", "list", "show", "find", "give", "me", "all", "each", "per", "than", "after",
    "before", "since", "between", "from", "their", "his", "her", "it", "that", "this", "do", "did",
    "does", "has", "have", "had", "rank", "highest", "lowest", "best", "worst", "number", "count",
    "total", "average", "avg", "more", "less", "over", "under", "ever", "year", "years",
}
# Words that make a two-word phrase meaningless ("the player", "which batter").
FILLER_WORDS = {"a", "an", "the", "of", "in", "on", "at", "to", "for", "by", "with", "and", "or", "is",
                "are", "was", "were", "be", "who", "what", "which", "when", "where", "how", "has", "have",
                "had", "do", "did", "does", "their", "his", "her", "its", "this", "that", "each", "all"}
# Column-name parts too generic to signal anything ("name" appears in many tables).
GENERIC_COLUMN_WORDS = {"id", "no", "name", "is", "by", "type"}


def normalize(word: str) -> str:
    """Lower-case and crudely singularise, so 'sixes'~'six', 'ODIs'~'odi', 'venues'~'venue'."""
    w = word.lower()
    if len(w) > 4 and w.endswith(("xes", "ches", "shes", "sses")):
        return w[:-2]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def stem(word: str) -> str:
    """Cruder than normalize: strip endings so word forms meet.
    dismissed/dismissal -> dismiss, bowlers/bowling -> bowl, played/player -> play, batter/batting -> batt."""
    for suffix in ("ers", "er", "ing", "ed", "al", "es", "s", "e"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def words(s: str) -> list[str]:
    """Split text or snake_case names into normalised words; drop pure numbers."""
    return [normalize(w) for w in re.findall(r"[a-zA-Z]+[0-9]*[a-zA-Z]*", s)]


# ---- Name matching ("Rohit Sharma" in a question vs "RG Sharma" in the data) ----
def name_tokens(s: str) -> list[str]:
    return re.findall(r"[a-z]+", str(s).lower())


def capitalized_phrases(question: str) -> list[list[str]]:
    """Runs of Capitalised words, e.g. 'How many runs did Rohit Sharma score' -> [['Rohit', 'Sharma']]."""
    phrases, current = [], []
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9.'-]*", question):     # keep digits: 'T20Is' is one word
        tok = re.sub(r"'s$", "", tok).strip(".'-")
        if len(tok) > 1 and tok[0].isupper() and tok.lower() not in STOPWORDS:
            current.append(tok)
        else:
            if current:
                phrases.append(current)
            current = []
    if current:
        phrases.append(current)
    return phrases


def name_match_score(query: list[str], value: str) -> int:
    """3 = same name, 2 = same surname + matching first initial ('rohit sharma' ~ 'RG Sharma'),
    1 = surname only (when the question gives just one word), 0 = no match."""
    v = name_tokens(value)
    if not v or v[-1] != query[-1]:
        return 0
    if v == query:
        return 3
    if len(query) == 1:
        return 1
    if len(v) >= 2 and v[0][0] == query[0][0]:
        return 2
    return 0


@dataclass
class Table:
    name: str
    ddl: str                                          # CREATE TABLE statement, with its comments
    columns: list[str]
    foreign_keys: list[tuple[str, str, str]]          # (column, referenced table, referenced column)
    sample_rows: list[tuple]
    primary_key: str | None = None
    categories: dict[str, list[str]] = field(default_factory=dict)   # column -> all its values


@dataclass
class PrunedSchema:
    tables: list[str]                 # chosen tables, in prompt order
    text: str                         # schema text for the prompt
    reasons: dict[str, list[str]]     # table -> why it was picked (for debugging / the UI)
    value_hints: list[str]            # e.g. "matches.format = 'ODI'"
    question: str = ""                # question with resolved names written in, for the LLM


class SchemaPruner:
    def __init__(self, db_path: Path = config.DB_PATH):
        connect_readonly(db_path)          # fail early with a clear message if the file is missing
        # Read-only connection: the pruner can never change the data.
        self.engine = create_engine("sqlite://", creator=lambda: connect_readonly(db_path))
        self.tables: dict[str, Table] = {}
        self.value_index: dict[str, list[tuple[str, str, str]]] = {}  # phrase -> [(table, col, value)]
        # Big "name" columns (e.g. 5,584 player names): (table, col) -> {surname: [full values]}
        self.name_index: dict[tuple[str, str], dict[str, list[str]]] = {}
        self._load()
        self.graph = self._build_graph()

    # ------------------------------------------------------------------ load
    def _load(self):
        insp = inspect(self.engine)
        with self.engine.connect() as conn:
            for name in insp.get_table_names():
                ddl = conn.execute(text("SELECT sql FROM sqlite_master WHERE name = :n"),
                                   {"n": name}).scalar()
                cols = insp.get_columns(name)
                fks = [(fk["constrained_columns"][0], fk["referred_table"], fk["referred_columns"][0])
                       for fk in insp.get_foreign_keys(name)]
                rows = conn.execute(text(f'SELECT * FROM "{name}" LIMIT {config.SAMPLE_ROWS}')).fetchall()
                pk = insp.get_pk_constraint(name)["constrained_columns"]
                table = Table(name, ddl, [c["name"] for c in cols], fks, [tuple(r) for r in rows],
                              pk[0] if len(pk) == 1 else None)

                for c in cols:
                    if "CHAR" not in str(c["type"]).upper() and "TEXT" not in str(c["type"]).upper():
                        continue
                    col = c["name"]
                    n = conn.execute(text(f'SELECT COUNT(DISTINCT "{col}") FROM "{name}"')).scalar()
                    if n > config.VALUE_INDEX_MAX:
                        # Too many to list, but searchable by surname -- only if it names one thing per
                        # row (players.name), not a label shared by many rows (matches.event_name).
                        row_count = conn.execute(text(f'SELECT COUNT(*) FROM "{name}"')).scalar()
                        if "name" in col.lower() and n >= 0.8 * row_count:
                            index = self.name_index.setdefault((name, col), {})
                            for (v,) in conn.execute(text(f'SELECT DISTINCT "{col}" FROM "{name}" '
                                                          f'WHERE "{col}" IS NOT NULL')):
                                toks = name_tokens(v)
                                if toks:
                                    index.setdefault(toks[-1], []).append(v)
                        continue
                    values = [v for (v,) in conn.execute(
                        text(f'SELECT DISTINCT "{col}" FROM "{name}" WHERE "{col}" IS NOT NULL ORDER BY 1'))]
                    if n <= config.CATEGORY_MAX_VALUES:
                        table.categories[col] = values
                    for v in values:
                        if re.fullmatch(r"[\d/\-\s.:]+", str(v)):     # skip dates, seasons, numbers
                            continue
                        phrase = " ".join(words(str(v)))
                        if phrase:
                            self.value_index.setdefault(phrase, []).append((name, col, v))
                self.tables[name] = table

    def _build_graph(self) -> dict[str, set[str]]:
        """Undirected foreign-key graph: table -> tables it can join to directly."""
        graph = {t: set() for t in self.tables}
        for t in self.tables.values():
            for _, ref, _ in t.foreign_keys:
                if ref in graph and ref != t.name:
                    graph[t.name].add(ref)
                    graph[ref].add(t.name)
        return graph

    # ----------------------------------------------------------------- names
    def _popularity(self, table: str, col: str, value: str) -> list[tuple[object, int]]:
        """For each row with this name: (primary key, how many rows elsewhere point to it).
        A star player with 500 matches outranks an unknown namesake with 7."""
        t = self.tables[table]
        if not t.primary_key:
            return [(None, 0)]
        children = [(c.name, fk_col) for c in self.tables.values()
                    for fk_col, ref, ref_col in c.foreign_keys if ref == table and ref_col == t.primary_key]
        out = []
        with self.engine.connect() as conn:
            ids = [r[0] for r in conn.execute(
                text(f'SELECT "{t.primary_key}" FROM "{table}" WHERE "{col}" = :v'), {"v": value})]
            for pk in ids:
                n = sum(conn.execute(text(f'SELECT COUNT(*) FROM "{c}" WHERE "{fk}" = :id'), {"id": pk}).scalar()
                        for c, fk in children)
                out.append((pk, n))
        return out

    def lookup_names(self, question: str) -> list[dict]:
        """Match capitalised names in the question to values in big name columns."""
        # Text in quotes ('Let There Be Rock', "AC/DC") is an exact value the user typed: don't
        # split it into words and guess. (?<!\w) skips apostrophes like Kohli's.
        question = re.sub(r"(?<!\w)'[^']+'(?!\w)|\"[^\"]+\"", " ", question)
        found = []
        for phrase in capitalized_phrases(question):
            toks = [t.lower() for t in phrase]
            best = None    # ((score, span length), table, col, values, text)
            for end in range(len(toks)):
                for start in range(max(0, end - 2), end + 1):          # spans of 1-3 words
                    span = toks[start:end + 1]
                    for (table, col), index in self.name_index.items():
                        scored = [(name_match_score(span, v), v) for v in index.get(span[-1], [])]
                        scored = [(s, v) for s, v in scored if s > 0]
                        if not scored:
                            continue
                        key = (max(s for s, _ in scored), len(span))
                        if best is None or key > best[0]:
                            min_score = 1 if len(span) == 1 else 2
                            values = [(s, v) for s, v in scored if s >= min_score]
                            best = (key, table, col, values, " ".join(phrase[start:end + 1]))
            if not best:
                continue
            _, table, col, values, said = best
            # Exact matches first (score 3), then initials (2), then surname only (1); popularity breaks ties.
            ranked = sorted(((score, n, v, pk) for score, v in sorted(values, reverse=True)[:15]
                             for pk, n in self._popularity(table, col, v)), reverse=True)
            if ranked:
                found.append(dict(table=table, column=col, said=said,
                                  pk_column=self.tables[table].primary_key,
                                  candidates=[(v, pk, n) for _, n, v, pk in ranked[:3]]))
        return found

    # ----------------------------------------------------------------- score
    def score_tables(self, question: str):
        q_words = [w for w in words(question) if w not in STOPWORDS]
        q_phrase = f" {' '.join(words(question))} "
        scores = {t: 0 for t in self.tables}
        reasons = {t: [] for t in self.tables}
        hints = []

        # Compare stems, so 'dismissed' meets column 'dismissal' and 'bowlers' meets 'bowling_innings'.
        for t in self.tables.values():
            table_words = [stem(x) for x in words(t.name)]
            for w in {stem(x) for x in q_words}:
                if table_words == [w]:                 # 'match' -> matches
                    scores[t.name] += 3
                    reasons[t.name].append(f"table name = '{w}'")
                elif w in table_words:                 # 'match' -> match_players (weaker)
                    scores[t.name] += 1
                    reasons[t.name].append(f"table name ~ '{w}'")
                for col in t.columns:
                    if col.endswith("_id"):            # join keys: meaning comes from the table name
                        continue
                    parts = [stem(p) for p in words(col) if p not in GENERIC_COLUMN_WORDS]
                    if parts == [w]:
                        scores[t.name] += 2
                        reasons[t.name].append(f"column {col} = '{w}'")
                    elif w in parts:
                        scores[t.name] += 1
                        reasons[t.name].append(f"column {col} ~ '{w}'")

        # Two-word phrases that appear in a table's comments: "team total" -> innings
        # ("runs -- team total including extras"). Phrases only: single words are too common.
        q_all = words(question)
        bigrams = {f"{a} {b}" for a, b in zip(q_all, q_all[1:])
                   if a not in FILLER_WORDS and b not in FILLER_WORDS and min(len(a), len(b)) >= 3}
        for t in self.tables.values():
            comment = " " + " ".join(words(" ".join(re.findall(r"--(.*)", t.ddl or "")))) + " "
            for bg in bigrams:
                if f" {bg} " in comment:
                    scores[t.name] += 2
                    reasons[t.name].append(f"comment mentions '{bg}'")

        # Names too numerous to list (players): "Rohit Sharma" -> 'RG Sharma', with its id
        name_scored = set()
        for hit in self.lookup_names(question):
            table, col, pk_col = hit["table"], hit["column"], hit["pk_column"]
            (value, pk, _), others = hit["candidates"][0], hit["candidates"][1:]
            if table not in name_scored:          # two names shouldn't drown out other tables
                scores[table] += 2
                name_scored.add(table)
            reasons[table].append(f"name '{hit['said']}' -> '{value}'")
            hint = f"{table}.{col} = '{value}'"
            if pk_col and pk is not None:
                hint += f" (use {table}.{pk_col} = {pk}; this is '{hit['said']}')"
            if others:
                hint += ". Less likely: " + ", ".join(f"'{v}' ({pk_col} {p})" for v, p, _ in others)
            hints.append(hint)

        # Values stored in the data, matched as whole phrases ("south africa", "odi")
        for phrase, hits in self.value_index.items():
            if f" {phrase} " in q_phrase:
                for table, col, value in hits:
                    scores[table] += 2
                    reasons[table].append(f"value {col} = '{value}'")
                    hints.append(f"{table}.{col} = '{value}'")
        return scores, reasons, hints

    # ---------------------------------------------------------------- select
    def _shortest_path(self, starts: set[str], goal: str) -> list[str]:
        """BFS from any table in `starts` to `goal`; returns the tables on the path."""
        queue = deque([(s, [s]) for s in starts])
        seen = set(starts)
        while queue:
            node, path = queue.popleft()
            if node == goal:
                return path
            for nxt in self.graph[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, path + [nxt]))
        return [goal]                                  # not connected: include it anyway

    def select_tables(self, question: str):
        scores, reasons, hints = self.score_tables(question)
        best = max(scores.values())
        if best == 0:                                  # nothing matched: show everything
            return list(self.tables), {t: ["no match, full schema"] for t in self.tables}, hints

        # Keep every table with a real match (an exact column/value, or two weaker hints), not only
        # those near the top score: in "wickets ... in Test matches", `matches` scores 6 for the
        # filter while bowling_innings, which holds the answer, scores 2. Missing a table is a
        # guaranteed failure; an extra one costs a few prompt tokens.
        seeds = [t for t, s in scores.items()
                 if s > 0 and (s >= config.KEEP_MIN_SCORE or s >= best * config.KEEP_SCORE_RATIO)]
        chosen = set(seeds)

        # 1 hop along foreign keys from the seeds to the tables they reference (e.g. players, teams)
        for t in seeds:
            for _, ref, _ in self.tables[t].foreign_keys:
                if ref not in chosen:
                    chosen.add(ref)
                    reasons[ref].append(f"referenced by {t}")

        # Bridge tables: make sure every seed can be joined to the others
        connected = {seeds[0]}
        for t in seeds[1:]:
            for step in self._shortest_path(connected, t):
                if step not in chosen:
                    reasons[step].append("bridge for join")
                chosen.add(step)
                connected.add(step)

        ordered = sorted(chosen, key=lambda t: -scores[t])
        return ordered, {t: reasons[t] for t in ordered}, hints

    # ---------------------------------------------------------------- render
    def render(self, table_names: list[str], hints: list[str] | None = None) -> str:
        parts = []
        for name in table_names:
            t = self.tables[name]
            block = [t.ddl.strip() + ";"]
            for col, values in t.categories.items():
                shown = ", ".join(repr(v) for v in values)
                block.append(f"-- {name}.{col} values: {shown}")
            if t.sample_rows:
                block.append(f"/* {len(t.sample_rows)} example rows:")
                block.append(" | ".join(t.columns))
                block += [" | ".join("NULL" if v is None else str(v) for v in row) for row in t.sample_rows]
                block.append("*/")
            parts.append("\n".join(block))
        if hints:
            parts.append("-- Values mentioned in the question: " + "; ".join(dict.fromkeys(hints)))
        return "\n\n".join(parts)

    def annotate_question(self, question: str) -> str:
        """Write resolved names into the question itself; small models notice them there.
        'runs by Rohit Sharma' -> "runs by Rohit Sharma [players.name = 'RG Sharma', player_id 107]" """
        for hit in self.lookup_names(question):
            value, pk, _ = hit["candidates"][0]
            if value == hit["said"] and len(hit["candidates"]) == 1:
                continue                                   # already exact and unambiguous
            tag = f"{hit['table']}.{hit['column']} = '{value}'"
            if hit["pk_column"] and pk is not None:
                tag += f", {hit['pk_column']} {pk}"
            question = question.replace(hit["said"], f"{hit['said']} [{tag}]", 1)
        return question

    def prune(self, question: str, focus: str | None = None) -> PrunedSchema:
        """question: text used to pick tables (may include earlier turns).
        focus: the current question to annotate for the LLM (defaults to `question`)."""
        tables, reasons, hints = self.select_tables(question)
        annotated = self.annotate_question(focus if focus is not None else question)
        return PrunedSchema(tables, self.render(tables, hints), reasons, hints, annotated)


# ---------------------------------------------------------------------- demo
if __name__ == "__main__":
    pruner = SchemaPruner()
    full = pruner.render(list(pruner.tables))
    print(f"Full schema: {len(pruner.tables)} tables, {len(full)} chars\n")

    questions = [
        "Rank players by balls per six in ODIs after 2022",
        "Which team won the most Test matches since 2015?",
        "Who has taken the most wickets in T20Is?",
        "How many matches were decided by D/L method?",
        "Which venues hosted the most matches?",
        "Top 5 run scorers for South Africa in ODIs",
    ]
    for q in questions:
        result = pruner.prune(q)
        print(f"Q: {q}")
        for t in result.tables:
            print(f"   {t:<16} <- {', '.join(result.reasons[t])}")
        if result.value_hints:
            print(f"   hints: {result.value_hints}")
        print(f"   schema text: {len(result.text)} chars ({100 * len(result.text) // len(full)}% of full)\n")
