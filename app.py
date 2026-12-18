"""
Streamlit dashboard: pick a database (the cricket sample or your own CSV / Excel files),
ask questions in English, and see the answer, the SQL and every attempt the agent made.

Run:  streamlit run app.py        (Ollama must be running)
"""

import hashlib
import re
from pathlib import Path

import requests
import streamlit as st

from src import chat_store, config
from src.agent_loop import SQLAgent
from src.data_loader import LoadError, load_files

st.set_page_config(page_title="SQL Agent", page_icon=":bar_chart:", layout="wide")

SAMPLE = "Sample: international cricket"
UPLOAD = "Upload CSV / Excel"
MODE_HELP = {
    "sqlcode": "query + table",
    "discuss": "talk about the data or the last answer, no new query",
    "both": "query + table + explanation in words",
}


# ---------------------------------------------------------------- helpers
def ollama_models() -> list[str] | None:
    """Local models installed in Ollama, or None if Ollama isn't running.
    ':cloud' models are left out: they are paid and would send the data off the laptop."""
    try:
        r = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        return sorted(m["name"] for m in r.json().get("models", []) if not m["name"].endswith(":cloud"))
    except requests.RequestException:
        return None


def get_agent(db_path: Path) -> SQLAgent:
    """One agent per browser session and database. It keeps the conversation history."""
    key = f"agent::{db_path}"
    if key not in st.session_state:
        with st.spinner("Reading the database schema..."):
            st.session_state[key] = SQLAgent(db_path)
    return st.session_state[key]


def to_message(r) -> dict:
    """AgentResult -> plain dict we can keep in session_state and redraw on every rerun."""
    msg = {"role": "assistant", "mode": r.mode, "ok": r.ok, "summary": r.summary, "reply": r.reply,
           "sql": r.sql, "tables": r.tables, "seconds": r.seconds, "recovered": r.recovered,
           "attempts": [dict(number=a.number, stage=a.stage, sql=a.sql, error=a.error, seconds=a.seconds)
                        for a in r.attempts],
           "df": None, "truncated": False}
    if r.ok and r.result is not None:
        msg["df"] = r.result.to_dataframe()
        msg["truncated"] = r.result.truncated
    return msg


def show_assistant(msg: dict, i: int):
    if msg["mode"] == "discuss":
        st.markdown(msg["reply"] or msg["summary"])
        st.caption(f"#discuss · {msg['seconds']:.1f}s")
        return
    if not msg["ok"]:
        st.error(msg["summary"])
    else:
        if msg["reply"]:
            st.markdown(msg["reply"])
        df = msg["df"]
        if df is not None and not df.empty:
            st.dataframe(df, hide_index=True, width="stretch")
            if msg["truncated"]:
                st.caption(f"Showing the first {len(df)} rows.")
            st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                               file_name="result.csv", mime="text/csv", key=f"dl{i}")
        else:
            st.info(msg["summary"])
    if msg["sql"]:
        st.code(msg["sql"], language="sql")
    tries = len(msg["attempts"])
    note = " · fixed itself after an error" if msg["recovered"] else ""
    st.caption(f"#{msg['mode']} · {msg['seconds']:.1f}s · {tries} attempt(s){note} · "
               f"tables: {', '.join(msg['tables'])}")
    if tries > 1 or not msg["ok"]:
        with st.expander("Attempts"):
            for a in msg["attempts"]:
                status = "OK" if a["stage"] == "ok" else f"failed at {a['stage']}"
                st.markdown(f"**Attempt {a['number']}** ({a['seconds']:.1f}s): {status}")
                if a["sql"]:
                    st.code(a["sql"], language="sql")
                if a["error"]:
                    st.caption(a["error"])


def show_schema(agent: SQLAgent, report=None):
    """The 'Data' tab: what the agent knows about each table."""
    if report is not None:
        warnings = report.schema.warnings
        if warnings:
            with st.expander(f"{len(warnings)} detection warning(s)", expanded=True):
                for w in warnings:
                    st.markdown(f"- {w}")
    for name, t in agent.pruner.tables.items():
        with st.expander(f"**{name}**  ·  {len(t.columns)} columns"):
            st.markdown(f"Primary key: `{t.primary_key or 'none'}`")
            for col, ref, ref_col in t.foreign_keys:
                st.markdown(f"Foreign key: `{col}` → `{ref}.{ref_col}`")
            if t.sample_rows:
                import pandas as pd
                st.dataframe(pd.DataFrame(t.sample_rows, columns=t.columns), hide_index=True)
            for col, values in t.categories.items():
                st.caption(f"{col}: {', '.join(map(str, values))}")


# ---------------------------------------------------------------- chats (saved in data/chats.db)
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("chat_id", None)
ss.setdefault("upload", None)          # {"db_path", "label", "report"} of the uploaded files in use


def start_new_chat():
    ss.chat_id = None
    ss.messages = []
    ss.restore_history = []            # the agent forgets the previous conversation


def open_chat(chat_id: str):
    chat = chat_store.load_chat(chat_id)
    if chat is None:
        return
    if chat["source"] == "upload":
        if not chat["db_path"].exists():
            ss.open_error = "The uploaded files of that chat are no longer on disk."
            return
        ss.upload = {"db_path": chat["db_path"], "label": chat["data_label"], "report": None}
        ss.source = UPLOAD
    else:
        ss.source = SAMPLE
    ss.chat_id = chat_id
    ss.messages = chat["messages"]
    ss.restore_history = chat["history"]  # follow-ups keep working after reopening
    ss.active_db = str(chat["db_path"])


def remove_chat(chat_id: str):
    chat_store.delete_chat(chat_id)
    if ss.chat_id == chat_id:
        start_new_chat()


# ---------------------------------------------------------------- sidebar (drawn first: chats stay
# visible even while the page waits for an upload)
with st.sidebar:
    st.button("New chat", on_click=start_new_chat, width="stretch", type="primary")
    st.header("Chats")
    saved = chat_store.list_chats()
    if not saved:
        st.caption("No saved chats yet. Every chat is saved automatically.")
    for c in saved:
        left, right = st.columns([6, 1])
        where = "cricket" if c["source"] == "sample" else (c["data_label"] or "upload")
        left.button(c["title"], key=f"open_{c['chat_id']}", on_click=open_chat, args=(c["chat_id"],),
                    width="stretch", help=f"{where} · {c['updated_at'].replace('T', ' ')}",
                    type="tertiary" if c["chat_id"] != ss.chat_id else "secondary")
        right.button("✕", key=f"del_{c['chat_id']}", on_click=remove_chat, args=(c["chat_id"],),
                     help="Delete this chat", type="tertiary")

    st.header("Model")
    models = ollama_models()
    if models is None:
        st.error(f"Ollama is not running at {config.OLLAMA_URL}. Start it, then refresh.")
        st.stop()
    default = models.index(config.MODEL_NAME) if config.MODEL_NAME in models else 0
    config.MODEL_NAME = st.selectbox("Ollama model", models, index=default)

    st.header("Reply type")
    mode = st.radio("Reply type", list(MODE_HELP), format_func=lambda m: f"#{m}: {MODE_HELP[m]}",
                    label_visibility="collapsed")
    st.caption("Or type a tag in the message: #sqlcode, #discuss, #both.")

# ---------------------------------------------------------------- data choice (top of the page)
st.title("Ask your data")
if ss.get("open_error"):
    st.warning(ss.pop("open_error"))
source = st.radio("Which data do you want to ask about?", [UPLOAD, SAMPLE], horizontal=True, key="source")
db_path, report, data_label = config.DB_PATH, None, ""
if source == UPLOAD:
    files = st.file_uploader("CSV or Excel files (one table per file / sheet)",
                             type=["csv", "tsv", "txt", "xlsx", "xlsm"], accept_multiple_files=True)
    if files:
        signature = tuple((f.name, f.size) for f in files)
        if ss.get("upload_signature") != signature:
            data = [(f.name, f.getvalue()) for f in files]
            # Named after the content, so a saved chat keeps pointing at the data it was about.
            digest = hashlib.sha1(b"".join(n.encode() + b"\0" + d for n, d in data)).hexdigest()[:12]
            target = config.UPLOAD_DIR / f"upload_{digest}.db"
            ss.pop(f"agent::{target}", None)
            try:
                with st.spinner("Detecting types, primary and foreign keys..."):
                    loaded = load_files(data, target)
            except LoadError as e:
                st.error(str(e))
                st.stop()
            ss.upload = {"db_path": target, "label": ", ".join(n for n, _ in data), "report": loaded}
            ss.upload_signature = signature
    if ss.upload:
        db_path, report, data_label = ss.upload["db_path"], ss.upload["report"], ss.upload["label"]
        st.success(f"Using: {data_label}. See the Data tab for the detected keys. "
                   "Upload other files to switch.")
    else:
        st.info("Upload one or more CSV / Excel files above. Each file (or Excel sheet) becomes a table; "
                "types, primary keys and links between files are detected automatically.")
        st.stop()

if ss.get("active_db") != str(db_path):      # switched data: start a fresh chat
    ss.active_db = str(db_path)
    start_new_chat()

agent = get_agent(db_path)
if "restore_history" in ss:                  # set when a chat is opened or a new one started
    agent.reset()
    agent.history.extend(ss.pop("restore_history"))

# ---------------------------------------------------------------- main area
tab_ask, tab_data = st.tabs(["Ask", "Data"])

with tab_data:
    show_schema(agent, report)

with tab_ask:
    if not ss.messages:
        st.caption("Examples: *Who are the top 5 run scorers in Test matches?* · "
                   "*How many times has James Anderson dismissed Virat Kohli?*"
                   if source == SAMPLE else "Ask anything about the uploaded tables.")
    for i, msg in enumerate(ss.messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["text"])
            else:
                show_assistant(msg, i)

question = st.chat_input("Ask a question about the data")
if question:
    typed_tag = re.search(r"#\s*(sqlcode|sql|discuss|both)\b", question, re.IGNORECASE)
    message = question if typed_tag else f"#{mode} {question}"    # the radio choice, unless a tag was typed
    ss.messages.append({"role": "user", "text": question})
    with tab_ask:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking... (first question after a while can take ~30 s while the model loads)"):
                result = agent.chat(message)
    ss.messages.append(to_message(result))
    if ss.chat_id is None:
        ss.chat_id = chat_store.new_chat_id()
    chat_store.save_chat(ss.chat_id, ss.messages, list(agent.history),
                         "upload" if source == UPLOAD else "sample", db_path, data_label)
    st.rerun()                                 # redraw: the answer in the chat, the chat in the sidebar

if source == SAMPLE:
    st.caption("Cricket data: [Cricsheet](https://cricsheet.org), licensed ODC-By 1.0. "
               "Men's internationals 2001 onwards; Afghanistan matches are withheld by the source.")
