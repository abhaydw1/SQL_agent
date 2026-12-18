"""
Export 4 plain files from cricket.db to test the upload feature -- like files a user would bring.

All keys and types are thrown away (CSV/Excel can't store them), headers are written the way
people type them ("Player Name"), and dates as DD/MM/YYYY. The detector then has to rediscover
the primary and foreign keys on its own, and we can check it against the real ones.

    python data/make_sample_upload.py           -> data/sample_upload/{teams.xlsx, players.csv, matches.csv, batting.csv}
    python -m src.data_loader data/sample_upload/*

Data: Cricsheet (https://cricsheet.org), ODC-By 1.0.
"""

import sqlite3
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
OUT = DATA_DIR / "sample_upload"

QUERIES = {
    "teams.xlsx": """SELECT team_id AS "Team ID", name AS "Team Name" FROM teams""",
    "players.csv": """SELECT player_id AS "Player ID", name AS "Player Name", main_team_id AS "Team ID"
                      FROM players""",
    "matches.csv": """SELECT m.match_id AS "Match ID", m.format AS "Format",
                             strftime('%d/%m/%Y', m.start_date) AS "Start Date",
                             v.name AS "Venue", v.city AS "City",
                             m.team1_id AS "Team1 ID", m.team2_id AS "Team2 ID",
                             m.winner_id AS "Winner ID", m.result AS "Result",
                             m.player_of_match_id AS "Player of Match ID"
                      FROM matches m LEFT JOIN venues v ON v.venue_id = m.venue_id""",
    "batting.csv": """SELECT match_id AS "Match ID", innings_no AS "Innings", player_id AS "Player ID",
                             team_id AS "Team ID", runs AS "Runs", balls AS "Balls", fours AS "Fours",
                             sixes AS "Sixes", dismissal AS "Dismissal", is_out AS "Is Out"
                      FROM batting_innings""",
}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    conn = sqlite3.connect(f"{(DATA_DIR / 'cricket.db').as_uri()}?mode=ro", uri=True)
    for name, sql in QUERIES.items():
        df = pd.read_sql_query(sql, conn)
        path = OUT / name
        if name.endswith(".xlsx"):
            df.to_excel(path, index=False)
        else:
            df.to_csv(path, index=False)
        print(f"{path.relative_to(DATA_DIR.parent)}: {len(df):,} rows")
    conn.close()
