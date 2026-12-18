"""
Work out a schema for uploaded tables, because CSV and Excel files carry no keys or types.

For each table (a pandas DataFrame) this detects:
  1. Clean names     "Player Name" -> player_name (snake_case, no SQL keywords, no duplicates)
  2. Column types    integer / real / text / date / datetime / boolean
                     dates like 19/11/2023 are rewritten as ISO '2023-11-19' so SQL can compare them
  3. Primary key     a column with no blanks and no repeats, preferring names like id / player_id
  4. Foreign keys    column A.x points to B's primary key when
                       - the names fit        (player_id -> players.player_id, team1_id -> teams)
                       - the values fit       (>= 90% of A.x's values exist in B's key)
                     Both are needed: a plain number column like 'runs' also "fits" the values
                     of a 1..N id column, so values alone would invent links.

The result renders as CREATE TABLE statements with PRIMARY KEY / FOREIGN KEY clauses and
comments, which data_loader.py writes into SQLite. From there the rest of the agent
(pruner, LLM, validator) works exactly as it does on the sample cricket database.

Run directly to try it:  python -m src.schema_detector
"""

import re
from dataclasses import dataclass, field

import pandas as pd

from src import config
from src.schema_pruner import normalize

# Words the LLM would have to quote if used as names: rename them instead ("order" -> order_col).
SQL_KEYWORDS = {
    "select", "from", "where", "group", "order", "by", "limit", "table", "join", "on", "as", "and",
    "or", "not", "null", "in", "is", "case", "when", "then", "else", "end", "index", "key", "values",
    "primary", "foreign", "references", "union", "all", "distinct", "having", "default", "check",
    "column", "create", "delete", "insert", "update", "drop", "into", "set", "transaction",
}

# Tried in this order; the first one that parses every value wins.
# Day-first comes before month-first (the Indian / British convention); see the ambiguity warning.
DATE_FORMATS = [
    ("%Y-%m-%d", "date"), ("%d/%m/%Y", "date"), ("%m/%d/%Y", "date"), ("%d-%m-%Y", "date"),
    ("%Y/%m/%d", "date"), ("%d.%m.%Y", "date"), ("%d-%b-%Y", "date"), ("%d %b %Y", "date"),
    ("%b %d, %Y", "date"), ("%d %B %Y", "date"), ("%B %d, %Y", "date"),
    ("%Y-%m-%d %H:%M:%S", "datetime"), ("%Y-%m-%d %H:%M", "datetime"), ("%Y-%m-%dT%H:%M:%S", "datetime"),
    ("%d/%m/%Y %H:%M", "datetime"), ("%m/%d/%Y %H:%M", "datetime"),
]
SQL_TYPES = {"integer": "INTEGER", "boolean": "INTEGER", "real": "REAL",
             "text": "TEXT", "date": "TEXT", "datetime": "TEXT"}


@dataclass
class ColumnInfo:
    name: str                 # clean name used in SQL
    original: str             # header as it appeared in the file
    kind: str                 # integer / real / text / date / datetime / boolean
    n_distinct: int
    n_null: int
    note: str = ""            # e.g. "dates were DD/MM/YYYY"

    @property
    def sql_type(self) -> str:
        return SQL_TYPES[self.kind]


@dataclass
class ForeignKey:
    column: str
    ref_table: str
    ref_column: str
    coverage: float           # share of this column's distinct values found in the referenced key


@dataclass
class TableInfo:
    name: str
    source: str               # file (and sheet) it came from
    n_rows: int
    columns: list[ColumnInfo]
    primary_key: str | None = None
    foreign_keys: list[ForeignKey] = field(default_factory=list)

    def column(self, name: str) -> ColumnInfo:
        return next(c for c in self.columns if c.name == name)

    def ddl(self) -> str:
        """CREATE TABLE text. Comments are kept by SQLite and shown to the LLM by the pruner."""
        lines: list[tuple[str, str]] = []               # (sql, comment)
        for c in self.columns:
            sql = f"{c.name} {c.sql_type}" + (" PRIMARY KEY" if c.name == self.primary_key else "")
            notes = []
            if c.kind == "date":
                notes.append("date as text 'YYYY-MM-DD'")
            elif c.kind == "datetime":
                notes.append("date and time as text 'YYYY-MM-DD HH:MM:SS'")
            elif c.kind == "boolean":
                notes.append(flag_meaning(c.name))
            if re.sub(r"[^0-9a-z]+", "_", c.original.lower()).strip("_") != c.name:
                notes.append(f"column '{c.original}' in the file")
            lines.append((sql, "; ".join(notes)))
        for fk in self.foreign_keys:
            lines.append((f"FOREIGN KEY ({fk.column}) REFERENCES {fk.ref_table}({fk.ref_column})", ""))
        body = []
        for i, (sql, comment) in enumerate(lines):
            sep = "," if i < len(lines) - 1 else ""
            body.append(f"    {sql}{sep}" + (f"  -- {comment}" if comment else ""))
        return f"CREATE TABLE {self.name} (\n" + "\n".join(body) + "\n)"


@dataclass
class DetectedSchema:
    tables: dict[str, TableInfo]
    frames: dict[str, pd.DataFrame]       # cleaned data, ready to write into SQLite
    warnings: list[str]

    def summary(self) -> str:
        out = []
        for t in self.tables.values():
            out.append(f"{t.name}  ({t.n_rows:,} rows, from {t.source})")
            out.append(f"    primary key : {t.primary_key or '(none found)'}")
            for fk in t.foreign_keys:
                cov = "" if fk.coverage == 1 else f"  ({fk.coverage:.0%} of values match)"
                out.append(f"    foreign key : {fk.column} -> {fk.ref_table}.{fk.ref_column}{cov}")
            kinds = ", ".join(f"{c.name} {c.kind}" for c in t.columns)
            out.append(f"    columns     : {kinds}")
        if self.warnings:
            out.append("\nWarnings:")
            out.extend(f"  - {w}" for w in self.warnings)
        return "\n".join(out)


# ---------------------------------------------------------------- names
def clean_name(raw: object, used: set[str], fallback: str) -> str:
    """'Player Name ' -> 'player_name'; '2023 Runs' -> 'c_2023_runs'; 'order' -> 'order_col'."""
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(raw)).strip("_").lower()
    if not s or s.startswith("unnamed"):
        s = fallback
    if s[0].isdigit():
        s = "c_" + s
    if s in SQL_KEYWORDS:
        s += "_col"
    name, i = s, 2
    while name in used:
        name, i = f"{s}_{i}", i + 1
    used.add(name)
    return name


def name_tokens(name: str) -> list[str]:
    """'team1_id' -> ['team', 'id'];  'batting_innings' -> ['batting', 'inning']."""
    return [normalize(re.sub(r"\d+", "", w)) for w in name.split("_") if re.sub(r"\d+", "", w)]


# ---------------------------------------------------------------- types
FLAG_PREFIX = re.compile(r"^(is|has|was|did|can|should)_(.+)$")


def flag_meaning(col: str) -> str:
    """Spell out a 0/1 column for the LLM: is_out -> "1 = out, 0 = not out".
    Without this, a small model prefers a text column whose values are listed (dismissal = 'caught')."""
    m = FLAG_PREFIX.match(col)
    if not m:
        return "1 = true, 0 = false"
    what = m.group(2).replace("_", " ")
    return f"1 = {what}, 0 = not {what}"


def _is_text(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def _try_dates(values: pd.Series) -> tuple[str, str, bool] | None:
    """(format, kind, ambiguous) for the first format that parses every value, else None."""
    sample = values.head(300)
    if not sample.str.contains(r"\d", regex=True).all() or sample.str.len().max() > 30:
        return None
    for i, (fmt, kind) in enumerate(DATE_FORMATS):
        if pd.to_datetime(sample, format=fmt, errors="coerce").isna().any():
            continue
        if pd.to_datetime(values, format=fmt, errors="coerce").isna().any():
            continue
        # Would a later format with the day and month swapped also have parsed everything?
        swapped = {"%d/%m/%Y": "%m/%d/%Y", "%d/%m/%Y %H:%M": "%m/%d/%Y %H:%M"}.get(fmt)
        ambiguous = bool(swapped) and pd.to_datetime(values, format=swapped, errors="coerce").notna().all()
        return fmt, kind, ambiguous
    return None


def infer_column(s: pd.Series) -> tuple[pd.Series, str, str]:
    """Convert a column to its best type. Returns (converted series, kind, note)."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype("Int64"), "boolean", ""
    if pd.api.types.is_datetime64_any_dtype(s):                   # Excel date cells
        non = s.dropna()
        if (non == non.dt.normalize()).all():
            return s.dt.strftime("%Y-%m-%d"), "date", ""
        return s.dt.strftime("%Y-%m-%d %H:%M:%S"), "datetime", ""
    if pd.api.types.is_numeric_dtype(s):
        non = s.dropna()
        if pd.api.types.is_float_dtype(s) and len(non) and (non == non.round()).all() and non.abs().max() < 2**53:
            return s.astype("Int64"), "integer", ""                 # ints that became floats because of blanks
        return s, ("integer" if pd.api.types.is_integer_dtype(s) else "real"), ""
    if not _is_text(s):
        return s.astype(str), "text", ""

    s = s.astype("string").str.strip()
    s = s.mask(s == "")
    non = s.dropna()
    if non.empty:
        return s, "text", ""

    # Numbers stored as text ("12", "3.5"). Keep codes with leading zeros ("007", PIN codes) as text.
    nums = pd.to_numeric(non, errors="coerce")
    if nums.notna().all() and not non.str.match(r"^-?0\d").any():
        conv = pd.to_numeric(s, errors="coerce")
        return infer_column(conv)

    # true/false, yes/no
    lowered = set(non.str.lower().unique())
    if lowered <= {"true", "false"}:
        return s.str.lower().map({"true": 1, "false": 0}).astype("Int64"), "boolean", ""

    found = _try_dates(non)
    if found:
        fmt, kind, ambiguous = found
        out_fmt = "%Y-%m-%d" if kind == "date" else "%Y-%m-%d %H:%M:%S"
        conv = pd.to_datetime(s, format=fmt, errors="coerce").dt.strftime(out_fmt)
        note = f"read as {fmt.replace('%', '')}" + (" (ambiguous: also valid month-first)" if ambiguous else "")
        return conv, kind, note
    return s, "text", ""


# ---------------------------------------------------------------- keys
def pick_primary_key(table: str, df: pd.DataFrame, cols: list[ColumnInfo],
                     other_tables: list[str]) -> str | None:
    """Best column with no blanks and no repeats. Names decide between several such columns.
    A column named after another table (player_id when a players table exists) is a link to
    that table, not this table's key, even if each value happens to appear only once here."""
    n = len(df)
    if n == 0:
        return None
    singular = "_".join(name_tokens(table))
    others = {name_tokens(t)[-1] for t in other_tables if name_tokens(t)}
    ranked = []
    for pos, c in enumerate(cols):
        if c.kind not in ("integer", "text") or c.n_null or c.n_distinct != n:
            continue
        name = c.name
        if name == "id" or name in (f"{singular}_id", f"{singular}id"):
            rank = 0
        elif set(name_tokens(name)[:-1]) & others:
            continue
        elif name.endswith("_id") or name.endswith("id"):
            rank = 1
        elif name.endswith(("_code", "_key", "_no", "_number")) or name in ("code", "key_col"):
            rank = 2
        elif pos == 0 and c.kind == "integer":
            rank = 3
        elif c.kind == "text" and "name" in name and n > 1:
            rank = 4                                    # e.g. a players file keyed by player name
        else:
            continue
        ranked.append((rank, pos, name))
    return min(ranked)[2] if ranked else None


def name_score(col: str, ref_table: str, ref_col: str) -> int:
    """How strongly the names say col -> ref_table.ref_col.  3 = certain, 2 = likely, 0 = no hint."""
    table_toks = name_tokens(ref_table)
    singular = "_".join(table_toks)
    if ref_col != "id" and col == ref_col:
        return 3                                         # player_id -> players.player_id
    if col in (f"{singular}_{ref_col}", f"{singular}_id", f"{singular}id"):
        return 3                                         # team_id -> teams.id
    if ref_col != "id" and col.endswith("_" + ref_col):
        return 2                                         # striker_player_id -> players.player_id
    col_toks = name_tokens(col)
    if col_toks and col_toks[-1] == "id" and table_toks[-1] in col_toks[:-1]:
        return 2                                         # team1_id -> teams, player_of_match_id -> players
    return 0


def detect_foreign_keys(tables: dict[str, TableInfo], frames: dict[str, pd.DataFrame],
                        warnings: list[str]) -> None:
    key_values = {t.name: pd.Index(frames[t.name][t.primary_key].dropna().unique())
                  for t in tables.values() if t.primary_key}
    for t in tables.values():
        for c in t.columns:
            if c.name == t.primary_key or c.kind not in ("integer", "text") or c.n_distinct == 0:
                continue
            values = pd.Index(frames[t.name][c.name].dropna().unique())
            candidates = []
            for ref in tables.values():
                if ref.name == t.name or not ref.primary_key:
                    continue
                ref_col = ref.column(ref.primary_key)
                if ref_col.kind != c.kind:
                    continue
                score = name_score(c.name, ref.name, ref_col.name)
                # Text columns may link by value alone (a 'batter' column holding player names),
                # numbers never: any count column 'fits' inside a 1..N id range.
                if score == 0 and not (c.kind == "text" and c.n_distinct >= 3):
                    continue
                coverage = float(values.isin(key_values[ref.name]).mean())
                needed = config.FK_MIN_COVERAGE if score else 1.0
                if coverage >= needed:
                    candidates.append((score, coverage, ref.name, ref_col.name))
            if not candidates:
                if c.name.endswith("_id"):
                    warnings.append(f"{t.name}.{c.name} looks like an id but matched no table's key "
                                    f"(its table may not be uploaded, or the name gives no hint)")
                continue
            candidates.sort(reverse=True)
            best = candidates[0]
            if len(candidates) > 1 and candidates[1][:2] == best[:2]:
                options = ", ".join(c_[2] for c_ in candidates if c_[:2] == best[:2])
                warnings.append(f"{t.name}.{c.name} could point to {options}; left unlinked")
                continue
            score, coverage, ref_table, ref_col = best
            t.foreign_keys.append(ForeignKey(c.name, ref_table, ref_col, coverage))
            if coverage < 1:
                missing = round((1 - coverage) * c.n_distinct)
                warnings.append(f"{t.name}.{c.name} -> {ref_table}: {missing} value(s) have no match "
                                f"in {ref_table}.{ref_col} (joins will drop those rows)")


# ---------------------------------------------------------------- main entry
def detect_schema(raw_frames: dict[str, pd.DataFrame], sources: dict[str, str] | None = None) -> DetectedSchema:
    """raw_frames: {table name: DataFrame as read from the file}. Names get cleaned here too."""
    sources = sources or {}
    tables, frames, warnings = {}, {}, []
    used_tables: set[str] = set()
    names = {raw: clean_name(raw, used_tables, "table") for raw in raw_frames}
    for raw_name, df in raw_frames.items():
        name = names[raw_name]
        df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
        used_cols: set[str] = set()
        clean = pd.DataFrame(index=df.index)
        cols = []
        for i, orig in enumerate(df.columns):
            col = clean_name(orig, used_cols, f"column_{i + 1}")
            series, kind, note = infer_column(df[orig])
            # 0/1 numbers in a column named like a yes/no question (is_out, has_paid) are flags.
            if kind == "integer" and FLAG_PREFIX.match(col) and set(series.dropna().unique()) <= {0, 1}:
                kind = "boolean"
            clean[col] = series
            cols.append(ColumnInfo(col, str(orig), kind, int(series.nunique()), int(series.isna().sum()), note))
            if "ambiguous" in note:
                warnings.append(f"{name}.{col}: {note}. Check a date like 03/04 is right.")
        t = TableInfo(name, sources.get(raw_name, raw_name), len(clean), cols)
        t.primary_key = pick_primary_key(name, clean, cols, [n for n in names.values() if n != name])
        tables[name], frames[name] = t, clean
    detect_foreign_keys(tables, frames, warnings)
    return DetectedSchema(tables, frames, warnings)


if __name__ == "__main__":
    # Tiny made-up example: three "files" with no declared keys.
    teams = pd.DataFrame({"Team ID": [1, 2, 3], "Team Name": ["India", "Australia", "England"]})
    players = pd.DataFrame({"Player ID": [10, 11, 12, 13],
                            "Player Name": ["V Kohli", "RG Sharma", "TM Head", "JE Root"],
                            "Team ID": [1, 1, 2, 3]})
    scores = pd.DataFrame({"Match Date": ["19/11/2023", "19/11/2023", "05/10/2023", "14/10/2023"],
                           "Player ID": ["10", "13", "11", "12"], "Runs": ["54", "137", "", "11"],
                           "Sixes": [0, 4, 1, 0], "Not Out": ["False", "TRUE", "false", "false"]})
    schema = detect_schema({"teams": teams, "players": players, "scores": scores})
    print(schema.summary())
    print()
    for t in schema.tables.values():
        print(t.ddl(), end="\n\n")
    print(schema.frames["scores"])
