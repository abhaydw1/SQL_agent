"""
Build data/cricket.db from real men's international cricket data (Tests, ODIs, T20Is).

Source: Cricsheet (https://cricsheet.org), ball-by-ball data licensed under the
Open Data Commons Attribution License (ODC-By 1.0). Credit Cricsheet wherever
this data is shared or shown.

Coverage to keep in mind when checking answers:
  * Matches from roughly 2002 onward, so career totals for older players are incomplete.
  * Cricsheet withholds matches involving Afghanistan's men's team.
  * Player names are written the Cricsheet way, often initials + surname ("V Kohli").

Run from the project root (downloads ~50 MB into data/raw/ the first time):
    python data/setup_db.py
"""

import argparse
import json
import sqlite3
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
DEFAULT_DB = DATA_DIR / "cricket.db"
BASE_URL = "https://cricsheet.org/downloads/"
SOURCES = {                      # zip file -> format name we store
    "tests_male_json.zip": "Test",
    "odis_male_json.zip": "ODI",
    "t20s_male_json.zip": "T20I",
}

# Dismissals credited to the bowler (run outs, retirements etc. are not).
BOWLER_WICKETS = {"bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"}
# "Dismissals" that don't count as the batter being out.
NOT_OUT_KINDS = {"retired hurt", "retired not out"}

# --------------------------------------------------------------------------
# Schema. Comments inside CREATE TABLE are stored by SQLite, so the LLM will
# see them later when we show it the schema.
# --------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE teams (
    team_id  INTEGER PRIMARY KEY,
    name     TEXT NOT NULL UNIQUE          -- e.g. 'India', 'Australia'
);

CREATE TABLE venues (
    venue_id  INTEGER PRIMARY KEY,
    name      TEXT NOT NULL,
    city      TEXT                         -- NULL when the source has no city
);

CREATE TABLE players (
    player_id     INTEGER PRIMARY KEY,
    cricsheet_id  TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL,           -- Cricsheet style, e.g. 'V Kohli', 'RG Sharma'
    main_team_id  INTEGER REFERENCES teams(team_id)   -- team the player appeared for most
);

CREATE TABLE matches (
    match_id            INTEGER PRIMARY KEY,                      -- Cricsheet match id
    format              TEXT NOT NULL,                            -- Test / ODI / T20I
    start_date          TEXT NOT NULL,                            -- YYYY-MM-DD
    end_date            TEXT NOT NULL,                            -- differs from start_date for Tests
    season              TEXT,                                     -- e.g. '2023' or '2023/24'
    event_name          TEXT,                                     -- series or tournament name
    venue_id            INTEGER REFERENCES venues(venue_id),
    team1_id            INTEGER NOT NULL REFERENCES teams(team_id),
    team2_id            INTEGER NOT NULL REFERENCES teams(team_id),
    toss_winner_id      INTEGER REFERENCES teams(team_id),
    toss_decision       TEXT,                                     -- bat / field
    winner_id           INTEGER REFERENCES teams(team_id),        -- NULL for draw / tie / no result
    result              TEXT NOT NULL,                            -- win / draw / tie / no result
    win_by_runs         INTEGER,                                  -- NULL unless won by runs
    win_by_wickets      INTEGER,                                  -- NULL unless won by wickets
    win_by_innings      INTEGER NOT NULL DEFAULT 0,               -- 1 = innings victory (Tests)
    method              TEXT,                                     -- 'D/L' or 'Awarded', else NULL
    player_of_match_id  INTEGER REFERENCES players(player_id)
);

CREATE TABLE match_players (               -- playing XI of each team in each match
    match_id   INTEGER NOT NULL REFERENCES matches(match_id),
    player_id  INTEGER NOT NULL REFERENCES players(player_id),
    team_id    INTEGER NOT NULL REFERENCES teams(team_id),
    PRIMARY KEY (match_id, player_id)
);

CREATE TABLE innings (                     -- one row per team innings (super overs excluded)
    match_id         INTEGER NOT NULL REFERENCES matches(match_id),
    innings_no       INTEGER NOT NULL,     -- 1-2 in ODI/T20I, up to 4 in Tests
    batting_team_id  INTEGER NOT NULL REFERENCES teams(team_id),
    bowling_team_id  INTEGER NOT NULL REFERENCES teams(team_id),
    runs             INTEGER NOT NULL,     -- team total including extras
    wickets          INTEGER NOT NULL,
    legal_balls      INTEGER NOT NULL,     -- excludes wides and no-balls
    extras           INTEGER NOT NULL,
    declared         INTEGER NOT NULL DEFAULT 0,   -- 1 = declared (Tests)
    PRIMARY KEY (match_id, innings_no)
);

CREATE TABLE batting_innings (             -- one row per batter per innings
    batting_id        INTEGER PRIMARY KEY,
    match_id          INTEGER NOT NULL REFERENCES matches(match_id),
    innings_no        INTEGER NOT NULL,
    player_id         INTEGER NOT NULL REFERENCES players(player_id),
    team_id           INTEGER NOT NULL REFERENCES teams(team_id),
    batting_position  INTEGER NOT NULL,    -- order in which batters came to the crease
    runs              INTEGER NOT NULL,
    balls             INTEGER NOT NULL,    -- balls faced, excludes wides
    fours             INTEGER NOT NULL,
    sixes             INTEGER NOT NULL,
    dismissal         TEXT NOT NULL,       -- 'not out', 'caught', 'bowled', 'lbw', 'run out', ...
    is_out            INTEGER NOT NULL,    -- 1 = out, 0 = not out / retired hurt (use for averages)
    bowler_id         INTEGER REFERENCES players(player_id)   -- bowler credited, NULL if none
);

CREATE TABLE bowling_innings (             -- one row per bowler per innings
    bowling_id     INTEGER PRIMARY KEY,
    match_id       INTEGER NOT NULL REFERENCES matches(match_id),
    innings_no     INTEGER NOT NULL,
    player_id      INTEGER NOT NULL REFERENCES players(player_id),
    team_id        INTEGER NOT NULL REFERENCES teams(team_id),   -- bowling team
    balls_bowled   INTEGER NOT NULL,       -- legal balls only (no wides / no-balls)
    runs_conceded  INTEGER NOT NULL,       -- excludes byes and leg-byes
    wickets        INTEGER NOT NULL,
    maidens        INTEGER NOT NULL,
    wides          INTEGER NOT NULL,       -- runs given as wides
    noballs        INTEGER NOT NULL        -- runs given as no-ball extras
);
"""


class IdMap:
    """Gives each new key the next integer id: 'India' -> 1, 'Australia' -> 2, ..."""

    def __init__(self):
        self.ids = {}

    def get(self, key):
        if key is None:
            return None
        if key not in self.ids:
            self.ids[key] = len(self.ids) + 1
        return self.ids[key]


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------
def download(refresh=False):
    RAW_DIR.mkdir(exist_ok=True)
    for name in SOURCES:
        path = RAW_DIR / name
        if path.exists() and not refresh:
            continue
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(BASE_URL + name, path)


# --------------------------------------------------------------------------
# Parsing one match
# --------------------------------------------------------------------------
class Builder:
    def __init__(self):
        self.teams, self.venues, self.players = IdMap(), IdMap(), IdMap()
        self.player_names = {}                            # cricsheet id -> display name
        self.player_team_counts = defaultdict(Counter)    # player_id -> {team_id: matches}
        self.venue_info = {}                              # venue_id -> (name, city)
        self.matches, self.match_players, self.innings = [], [], []
        self.batting, self.bowling = [], []

    def add_match(self, match_id, data, fmt):
        info = data["info"]
        team_names = info["teams"]
        registry = info.get("registry", {}).get("people", {})

        def pid(name):
            key = registry.get(name, f"name:{name}")      # fall back to the name if unregistered
            self.player_names[key] = name
            return self.players.get(key)

        # Playing XIs
        for team, names in info.get("players", {}).items():
            team_id = self.teams.get(team)
            for name in names:
                p = pid(name)
                self.match_players.append((match_id, p, team_id))
                self.player_team_counts[p][team_id] += 1

        # Result
        outcome = info.get("outcome", {})
        by = outcome.get("by", {})
        winner = outcome.get("winner")
        result = outcome.get("result", "win" if winner else "no result")
        pom = info.get("player_of_match", [])
        venue_key = (info.get("venue"), info.get("city"))
        venue_id = self.venues.get(venue_key)
        self.venue_info[venue_id] = venue_key
        toss = info.get("toss", {})
        dates = info["dates"]

        self.matches.append((
            match_id, fmt, dates[0], dates[-1], str(info.get("season", "")),
            info.get("event", {}).get("name"), venue_id,
            self.teams.get(team_names[0]), self.teams.get(team_names[1]),
            self.teams.get(toss.get("winner")), toss.get("decision"),
            self.teams.get(winner), result,
            by.get("runs"), by.get("wickets"), 1 if "innings" in by else 0,
            outcome.get("method"), pid(pom[0]) if pom else None,
        ))

        balls_per_over = info.get("balls_per_over", 6)
        innings_no = 0
        for inn in data["innings"]:
            if inn.get("super_over"):
                continue
            innings_no += 1
            bat_team = inn["team"]
            bowl_team = team_names[1] if bat_team == team_names[0] else team_names[0]
            self._add_innings(match_id, innings_no, inn, bat_team, bowl_team, pid, balls_per_over)

    def _add_innings(self, match_id, innings_no, inn, bat_team, bowl_team, pid, balls_per_over):
        bat_team_id, bowl_team_id = self.teams.get(bat_team), self.teams.get(bowl_team)
        bat = {}     # player_id -> scorecard line, in order of arrival at the crease
        bowl = {}    # player_id -> bowling figures
        totals = dict(runs=0, wickets=0, legal=0, extras=0)

        def batter(p):
            if p not in bat:
                bat[p] = dict(pos=len(bat) + 1, runs=0, balls=0, fours=0, sixes=0,
                              dismissal="not out", is_out=0, bowler=None)
            return bat[p]

        for over in inn.get("overs", []):
            this_over = defaultdict(lambda: [0, 0])          # bowler -> [legal balls, conceded]
            for d in over["deliveries"]:
                striker = batter(pid(d["batter"]))
                batter(pid(d["non_striker"]))
                bowler = pid(d["bowler"])
                fig = bowl.setdefault(bowler, dict(balls=0, runs=0, wickets=0, maidens=0,
                                                   wides=0, noballs=0))
                runs, extras = d["runs"], d.get("extras", {})
                is_wide, is_noball = "wides" in extras, "noballs" in extras
                legal = not is_wide and not is_noball

                # Batter
                if not is_wide:
                    striker["balls"] += 1
                striker["runs"] += runs["batter"]
                if not runs.get("non_boundary"):
                    if runs["batter"] == 4:
                        striker["fours"] += 1
                    elif runs["batter"] == 6:
                        striker["sixes"] += 1

                # Bowler: byes and leg-byes are not the bowler's fault
                conceded = runs["batter"] + extras.get("wides", 0) + extras.get("noballs", 0)
                fig["balls"] += legal
                fig["runs"] += conceded
                fig["wides"] += extras.get("wides", 0)
                fig["noballs"] += extras.get("noballs", 0)
                this_over[bowler][0] += legal
                this_over[bowler][1] += conceded

                # Team
                totals["runs"] += runs["total"]
                totals["extras"] += runs["extras"]
                totals["legal"] += legal

                # Wickets
                for w in d.get("wickets", []):
                    out = batter(pid(w["player_out"]))
                    kind = w["kind"]
                    out["dismissal"] = kind
                    out["is_out"] = 0 if kind in NOT_OUT_KINDS else 1
                    if kind in BOWLER_WICKETS:
                        out["bowler"] = bowler
                        fig["wickets"] += 1
                    if kind not in NOT_OUT_KINDS:
                        totals["wickets"] += 1

            # Maiden: one bowler bowled the full over and conceded nothing
            if len(this_over) == 1:
                (b, (legal, conceded)), = this_over.items()
                if legal >= balls_per_over and conceded == 0:
                    bowl[b]["maidens"] += 1

        penalty = sum(inn.get("penalty_runs", {}).values())
        self.innings.append((match_id, innings_no, bat_team_id, bowl_team_id,
                             totals["runs"] + penalty, totals["wickets"], totals["legal"],
                             totals["extras"] + penalty, 1 if inn.get("declared") else 0))
        for p, s in bat.items():
            self.batting.append((match_id, innings_no, p, bat_team_id, s["pos"], s["runs"],
                                 s["balls"], s["fours"], s["sixes"], s["dismissal"], s["is_out"],
                                 s["bowler"]))
        for p, f in bowl.items():
            self.bowling.append((match_id, innings_no, p, bowl_team_id, f["balls"], f["runs"],
                                 f["wickets"], f["maidens"], f["wides"], f["noballs"]))

    # ----------------------------------------------------------------------
    def write(self, db_path):
        if db_path.exists():
            db_path.unlink()                              # always rebuild from scratch
        conn = sqlite3.connect(db_path)
        conn.execute("PRAGMA foreign_keys = ON")          # SQLite only enforces FKs when asked
        conn.executescript(SCHEMA)

        conn.executemany("INSERT INTO teams VALUES (?,?)",
                         [(i, name) for name, i in self.teams.ids.items()])
        conn.executemany("INSERT INTO venues VALUES (?,?,?)",
                         [(i, *self.venue_info[i]) for i in self.venue_info])
        conn.executemany("INSERT INTO players VALUES (?,?,?,?)", [
            (i, key, self.player_names[key],
             self.player_team_counts[i].most_common(1)[0][0] if self.player_team_counts[i] else None)
            for key, i in self.players.ids.items()
        ])
        conn.executemany(f"INSERT INTO matches VALUES ({','.join('?' * 18)})", self.matches)
        conn.executemany("INSERT OR IGNORE INTO match_players VALUES (?,?,?)", self.match_players)
        conn.executemany("INSERT INTO innings VALUES (?,?,?,?,?,?,?,?,?)", self.innings)
        conn.executemany("INSERT INTO batting_innings (match_id, innings_no, player_id, team_id, "
                         "batting_position, runs, balls, fours, sixes, dismissal, is_out, bowler_id) "
                         "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", self.batting)
        conn.executemany("INSERT INTO bowling_innings (match_id, innings_no, player_id, team_id, "
                         "balls_bowled, runs_conceded, wickets, maidens, wides, noballs) "
                         "VALUES (?,?,?,?,?,?,?,?,?,?)", self.bowling)
        conn.execute("CREATE INDEX idx_bat_player ON batting_innings(player_id)")
        conn.execute("CREATE INDEX idx_bowl_player ON bowling_innings(player_id)")
        conn.execute("CREATE INDEX idx_matches_format_date ON matches(format, start_date)")
        conn.commit()
        return conn


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def build(db_path):
    builder = Builder()
    for zip_name, fmt in SOURCES.items():
        with zipfile.ZipFile(RAW_DIR / zip_name) as zf:
            files = sorted(n for n in zf.namelist() if n.endswith(".json"))
            print(f"Parsing {len(files):>5} {fmt} matches ...")
            for name in files:
                builder.add_match(int(Path(name).stem), json.loads(zf.read(name)), fmt)
    return builder.write(db_path)


def print_summary(conn):
    print("\nRows per table")
    for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
        (n,) = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        print(f"  {table:<16} {n:>8}")
    first, last = conn.execute("SELECT MIN(start_date), MAX(start_date) FROM matches").fetchone()
    print(f"\nMatches from {first} to {last}")

    print("\nSanity check: best balls-per-six in ODIs since 2023 (min 300 balls)")
    query = """
        SELECT p.name, t.name AS team,
               SUM(b.balls) AS balls, SUM(b.sixes) AS sixes,
               ROUND(SUM(b.balls) * 1.0 / SUM(b.sixes), 1) AS balls_per_six
        FROM batting_innings b
        JOIN matches m ON m.match_id = b.match_id
        JOIN players p ON p.player_id = b.player_id
        JOIN teams   t ON t.team_id   = b.team_id
        WHERE m.format = 'ODI' AND m.start_date >= '2023-01-01'
        GROUP BY p.player_id
        HAVING SUM(b.sixes) > 0 AND SUM(b.balls) >= 300
        ORDER BY balls_per_six ASC
        LIMIT 5
    """
    for row in conn.execute(query):
        print("  ", row)


def main():
    parser = argparse.ArgumentParser(description="Build data/cricket.db from Cricsheet data.")
    parser.add_argument("--out", type=Path, default=DEFAULT_DB, help="where to write the .db file")
    parser.add_argument("--refresh", action="store_true", help="re-download the latest data")
    args = parser.parse_args()

    download(refresh=args.refresh)
    conn = build(args.out)
    print(f"\nCreated {args.out}")
    print_summary(conn)
    conn.close()


if __name__ == "__main__":
    main()
