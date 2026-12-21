"""
REST API for the agent, so other programs (not only the Streamlit app) can use it.

Run:   uvicorn api:app --reload        then open http://localhost:8000/docs to try every endpoint

  GET  /health             is Ollama reachable, which model is used
  POST /upload             CSV / Excel files -> a new database, returns its db_id
  GET  /schema/{db_id}     tables, columns, keys the agent sees ("sample" = cricket DB)
  POST /query              ask a question (#sqlcode / #discuss / #both tags work)
  POST /reset              forget a conversation's follow-up memory
"""

import hashlib
import threading

import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src import config
from src.agent_loop import SQLAgent
from src.data_loader import LoadError, load_files

app = FastAPI(title="Local Text-to-SQL Agent")
agents: dict[tuple[str, str], SQLAgent] = {}   # (db_id, session_id) -> agent with its own memory
gpu = threading.Lock()                          # one 4 GB GPU: answer one question at a time


class Query(BaseModel):
    question: str
    db_id: str = "sample"
    session_id: str = "default"                 # same id = follow-up questions remember earlier turns


def db_path(db_id: str):
    path = config.DB_PATH if db_id == "sample" else config.UPLOAD_DIR / f"api_{db_id}.db"
    if not path.exists():
        raise HTTPException(404, f"Unknown db_id '{db_id}'. Use 'sample' or an id from /upload.")
    return path


def get_agent(db_id: str, session_id: str) -> SQLAgent:
    key = (db_id, session_id)
    if key not in agents:
        agents[key] = SQLAgent(db_path(db_id))
    return agents[key]


@app.get("/health")
def health():
    try:
        requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=3).raise_for_status()
        return {"ok": True, "model": config.MODEL_NAME}
    except requests.RequestException:
        raise HTTPException(503, "Ollama is not running. Start it with: ollama serve")


@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)):
    data = [(f.filename, await f.read()) for f in files]
    db_id = hashlib.sha1(b"".join(name.encode() + raw for name, raw in data)).hexdigest()[:12]
    try:
        report = load_files(data, config.UPLOAD_DIR / f"api_{db_id}.db")
    except LoadError as e:
        raise HTTPException(400, str(e))
    return {"db_id": db_id, "tables": list(report.schema.tables), "warnings": report.schema.warnings}


@app.get("/schema/{db_id}")
def schema(db_id: str):
    tables = SQLAgent(db_path(db_id)).pruner.tables
    return {name: {"columns": t.columns, "primary_key": t.primary_key,
                   "foreign_keys": [{"column": c, "references": f"{r}.{rc}"} for c, r, rc in t.foreign_keys]}
            for name, t in tables.items()}


@app.post("/query")
def query(q: Query):
    agent = get_agent(q.db_id, q.session_id)
    with gpu:
        r = agent.chat(q.question)
    return {"ok": r.ok, "mode": r.mode, "sql": r.sql, "summary": r.summary, "reply": r.reply,
            "columns": r.result.columns if r.result else [],
            "rows": [list(row) for row in r.result.rows] if r.result else [],
            "attempts": [{"number": a.number, "stage": a.stage, "sql": a.sql, "error": a.error} for a in r.attempts],
            "seconds": round(r.seconds, 1)}


@app.post("/reset")
def reset(db_id: str = "sample", session_id: str = "default"):
    agents.pop((db_id, session_id), None)
    return {"ok": True}
