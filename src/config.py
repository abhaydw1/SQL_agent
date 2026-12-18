"""
All settings in one place, so changing the model or a limit is a one-line edit.
"""

from pathlib import Path

# ---- Paths ---------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DB_PATH = DATA_DIR / "cricket.db"                 # sample database built by data/setup_db.py
BENCHMARK_PATH = DATA_DIR / "benchmark_60.json"
UPLOAD_DIR = DATA_DIR / "uploads"                # SQLite files built from uploaded CSV / Excel

# ---- Model (Ollama) ------------------------------------------------------
OLLAMA_URL = "http://localhost:11434"
MODEL_NAME = "qwen2.5-coder:3b"   # swap to "qwen2.5-coder:7b" or a fine-tuned model to compare
TEMPERATURE = 0.0                 # 0 = always pick the most likely token -> repeatable SQL
NUM_CTX = 4096                    # context window in tokens; 4096 measured at ~2.2 GB VRAM on the GTX 1650
REQUEST_TIMEOUT_S = 120           # first call after idle can be slow while the model loads

# ---- Agent behaviour -----------------------------------------------------
MAX_RETRIES = 3                   # extra attempts after the first one fails (so up to 4 tries)
RETRY_TEMPERATURE = 0.3           # a little randomness on retries so the model doesn't repeat itself
SEED = 42                         # fixed seed keeps even the retries reproducible
HISTORY_TURNS = 3                 # past turns (question + SQL + first result rows) sent for follow-ups
HISTORY_RESULT_ROWS = 5           # result rows remembered per turn, so #discuss can talk about them
REPLY_MAX_TOKENS = 300            # cap on #discuss / #both answers in words
RESULT_LIMIT = 50                 # LIMIT added to queries that don't have one
QUERY_TIMEOUT_S = 10              # stop any single SQL query that runs longer than this
MAX_FETCH_ROWS = 1000             # never pull more rows than this into Python
SAMPLE_ROWS = 2                   # example rows shown to the model per table

# ---- Schema pruning ------------------------------------------------------
CATEGORY_MAX_VALUES = 15          # text columns with <= this many distinct values get them listed in the prompt
VALUE_INDEX_MAX = 150             # text columns with <= this many distinct values are searched for question words
KEEP_SCORE_RATIO = 0.5            # keep tables scoring >= this fraction of the best table's score
KEEP_MIN_SCORE = 2                # ...and any table scoring this much (one exact column / value match)

# ---- Uploads (data_loader.py / schema_detector.py) -----------------------
FK_MIN_COVERAGE = 0.9             # a name-matched foreign key needs >= 90% of its values in the other table's key
