"""
Turn uploaded CSV / Excel files into a SQLite database the agent can query.

  files  ->  pandas DataFrames  ->  schema_detector (types, keys)  ->  SQLite file
             (one per CSV,                                             CREATE TABLE with PRIMARY KEY,
              one per Excel sheet)                                     FOREIGN KEY and comments, + rows

The agent never sees the files: it gets the SQLite path, and the pruner reads tables, keys and
comments from it the same way it does for the sample cricket database.

Run directly:
  python -m src.data_loader players.csv matches.xlsx --out data/uploads/my_data.db
  python -m src.agent_loop --db data/uploads/my_data.db
"""

import argparse
import csv
import io
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src import config
from src.schema_detector import DetectedSchema, detect_schema

CSV_EXTENSIONS = {".csv", ".tsv", ".txt"}
EXCEL_EXTENSIONS = {".xlsx", ".xlsm"}
MAX_FILE_MB = 200


class LoadError(Exception):
    """A file that can't be read: wrong type, empty, unreadable encoding."""


@dataclass
class LoadReport:
    db_path: Path
    schema: DetectedSchema

    def summary(self) -> str:
        return f"Database: {self.db_path}\n\n{self.schema.summary()}"


# ---------------------------------------------------------------- reading
def _read_csv(data: bytes, name: str) -> pd.DataFrame:
    # Excel on Windows often saves as cp1252 (e.g. curly quotes); utf-8-sig handles the BOM.
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise LoadError(f"{name}: could not read the text encoding")
    try:
        sep = csv.Sniffer().sniff(text[:65536], delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    try:
        # Semicolon files come from European Excel, which writes decimals as 12,5.
        decimal = "," if sep == ";" else "."
        return pd.read_csv(io.StringIO(text), sep=sep, decimal=decimal, skipinitialspace=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise LoadError(f"{name}: not a valid CSV ({e})") from e


def read_file(name: str, data: bytes) -> dict[str, pd.DataFrame]:
    """One file -> {table name: DataFrame}. Each non-empty Excel sheet becomes its own table."""
    ext = Path(name).suffix.lower()
    stem = Path(name).stem
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise LoadError(f"{name}: larger than {MAX_FILE_MB} MB")
    if ext in CSV_EXTENSIONS:
        frames = {stem: _read_csv(data, name)}
    elif ext in EXCEL_EXTENSIONS:
        try:
            sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, engine="openpyxl")
        except Exception as e:                     # openpyxl raises many types for broken files
            raise LoadError(f"{name}: not a readable Excel file ({e})") from e
        sheets = {s: df for s, df in sheets.items() if not df.dropna(how="all").empty}
        # One sheet: name the table after the file. Several: file_sheet.
        frames = {stem: next(iter(sheets.values()))} if len(sheets) == 1 else \
                 {f"{stem}_{s}": df for s, df in sheets.items()}
    else:
        raise LoadError(f"{name}: unsupported file type '{ext}' (use CSV or .xlsx)")
    frames = {k: v for k, v in frames.items() if not v.dropna(how="all").empty}
    if not frames:
        raise LoadError(f"{name}: no data found")
    return frames


# ---------------------------------------------------------------- writing
def write_database(schema: DetectedSchema, db_path: Path) -> None:
    """Write to a temporary file first, then swap it in, so a failed load never leaves half a database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    try:
        # SQLite only checks foreign keys when asked to, so table order doesn't matter here.
        for t in schema.tables.values():
            conn.execute(t.ddl())
        for t in schema.tables.values():
            df = schema.frames[t.name].astype(object).where(schema.frames[t.name].notna(), None)
            cols = ", ".join(c.name for c in t.columns)
            marks = ", ".join("?" for _ in t.columns)
            conn.executemany(f"INSERT INTO {t.name} ({cols}) VALUES ({marks})",
                             df.itertuples(index=False, name=None))
            for fk in t.foreign_keys:                  # joins on these columns stay fast
                conn.execute(f"CREATE INDEX idx_{t.name}_{fk.column} ON {t.name}({fk.column})")
        conn.commit()
    finally:
        conn.close()
    os.replace(tmp, db_path)


def load_files(files: list[tuple[str, bytes]], db_path: Path | None = None) -> LoadReport:
    """files: [(file name, raw bytes)] -- the form Streamlit's uploader gives us.
    Returns the report; raises LoadError if any file can't be read."""
    if not files:
        raise LoadError("no files given")
    raw, sources = {}, {}
    for name, data in files:
        for table, df in read_file(name, data).items():
            key = table if table not in raw else f"{table}_{len(raw)}"
            raw[key] = df
            sources[key] = name if table == Path(name).stem else f"{name}, sheet '{table[len(Path(name).stem) + 1:]}'"
    schema = detect_schema(raw, sources)
    db_path = db_path or config.UPLOAD_DIR / "uploaded.db"
    write_database(schema, db_path)
    return LoadReport(db_path, schema)


def load_paths(paths: list[Path], db_path: Path | None = None) -> LoadReport:
    return load_files([(p.name, p.read_bytes()) for p in paths], db_path)


def main():
    parser = argparse.ArgumentParser(description="Load CSV / Excel files into a SQLite database.")
    parser.add_argument("files", nargs="+", type=Path, help="CSV or .xlsx files")
    parser.add_argument("--out", type=Path, default=config.UPLOAD_DIR / "uploaded.db",
                        help="SQLite file to create (replaced if it exists)")
    args = parser.parse_args()
    try:
        report = load_paths(args.files, args.out)
    except (LoadError, FileNotFoundError) as e:
        raise SystemExit(f"Error: {e}")
    print(report.summary())
    print(f"\nAsk questions with:  python -m src.agent_loop --db {args.out}")


if __name__ == "__main__":
    main()
