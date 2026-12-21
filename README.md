# Local Text-to-SQL Agent

Ask questions about your own data in plain English. Upload CSV or Excel files (or use the built-in cricket database), and a small LLM running **locally** writes the SQL. The agent checks that the query is safe, runs it read-only, and shows you the query and the result. Nothing leaves your machine.

![Architecture](diagram.svg)

## Features
- **Upload any CSV / Excel file.** Column types, primary keys and foreign keys are detected automatically, because CSV files carry no keys.
- **Schema pruning.** Only the tables relevant to the question are sent to the model, found by keyword, value and stem matching, foreign-key expansion and bridge-table search.
- **Safe execution.**
  - Every query is parsed with `sqlglot` and must be a single `SELECT`; anything that writes data is blocked.
  - The database is opened read-only, with a timeout and a row cap.
- **Self-correction.** When a query fails, the agent retries with hints built from the actual error, e.g. "column X exists in table Y, join with ...".
- **Name resolution.** "Rohit Sharma" is matched to how the data spells it ('RG Sharma').
- **Three reply modes.**
  - `#sqlcode`: runs the query and shows the table.
  - `#discuss`: talks about the data and previous answers, without running SQL.
  - `#both`: runs the query and explains the result in words.
- **Streamlit dashboard.** Chat, result tables, CSV download, the SQL and every attempt, and saved chats.
- **Fine-tuning.** QLoRA notebooks for Kaggle (free T4 GPU) that produce a GGUF model you can load into Ollama.

## Results

Execution accuracy: a question counts as correct when the agent's result matches the result of the reference SQL.

| Model | Spider dev (held-out databases) | Chinook, uploaded as CSV, never seen while building (30 questions) |
|---|---|---|
| Qwen2.5-Coder-3B (base) | 64% | 67% (20/30) |
| + QLoRA fine-tuned on Spider | **74%** | **80% (24/30)** |

- **Fine-tuning setup:** QLoRA (4-bit NF4, LoRA rank 16 on all projections, ~0.96% of weights trained), on prompts built by the agent's own pruner, including retry-with-error examples.
- **Names check:** if an answer shows only ids (e.g. `albumid 141`), the agent asks the model once more for the matching name, with the exact JOIN to use. This took the Spider model from 23/30 to 24/30 (group-by questions 6 → 8).
- **Hardware:** everything runs on a laptop GTX 1650 (4 GB VRAM).

## Quick start
Requirements: Python 3.11 and [Ollama](https://ollama.com).

```bash
pip install -r requirements.txt
ollama pull qwen2.5-coder:3b
streamlit run app.py
```

Command-line usage:

```bash
python -m src.agent_loop                  # ask questions in the terminal (cricket DB)
python -m src.data_loader a.csv b.xlsx --out data/uploads/mine.db
python -m src.agent_loop --db data/uploads/mine.db
python -m src.evaluate --model qwen2.5-coder:3b                      # cricket benchmark
python -m src.evaluate --bench data/benchmark_chinook.json --db data/uploads/chinook.db
```

REST API (FastAPI), for other programs:

```bash
uvicorn api:app --reload        # then open http://localhost:8000/docs
```

| Endpoint | What it does |
|---|---|
| `GET /health` | Checks that Ollama is running |
| `POST /upload` | CSV / Excel files → a new database; returns its `db_id` |
| `GET /schema/{db_id}` | Tables, columns and detected keys (`sample` = cricket DB) |
| `POST /query` | `{"question": "...", "db_id": "sample", "session_id": "default"}` → SQL, rows, every attempt |
| `POST /reset` | Clears a conversation's follow-up memory |

To use the fine-tuned model:
1. Run `notebooks/finetune_qwen_spider.ipynb` on Kaggle.
2. Put the resulting `.gguf` file in `models/`.
3. Register it with Ollama:

```bash
cd models && ollama create qwen-sql-spider -f Modelfile.spider
```

## Project structure
```
app.py                  Streamlit dashboard
api.py                  FastAPI REST API
src/
  agent_loop.py         SQLAgent: prune -> LLM -> validate -> run -> retry
  schema_pruner.py      picks relevant tables, resolves names
  llm_client.py         Ollama calls with JSON-schema output (Pydantic)
  ast_validator.py      sqlglot safety checks
  db_executor.py        read-only SQLite execution
  data_loader.py        CSV / Excel -> SQLite
  schema_detector.py    types, primary keys, foreign keys for keyless files
  chat_store.py         saved chats
  evaluate.py           benchmark runner (execution accuracy)
data/
  setup_db.py           builds cricket.db from Cricsheet
  benchmark_60.json     cricket questions + reference SQL
  benchmark_chinook.json
notebooks/              QLoRA fine-tuning notebooks (Kaggle) and their generators
results/                saved benchmark runs
```

## Data credits
- **Cricket data:** [Cricsheet](https://cricsheet.org), licensed under the Open Data Commons Attribution License (ODC-By 1.0). Rebuild or refresh it with `python data/setup_db.py`.
- **Chinook sample database:** [lerocha/chinook-database](https://github.com/lerocha/chinook-database), MIT License. Its people are fictional.
- **Spider:** Yu et al., 2018, licensed CC BY-SA 4.0; used for fine-tuning.
