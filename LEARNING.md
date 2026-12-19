# Learning guide: Local Text-to-SQL Agent

**For the tutor (Codex or any AI):**
- The student built this project with an AI assistant and now needs to understand it well enough to explain it in job interviews.
- They know SQL, Python/pandas, DSA and ML theory.
- Teach one section at a time:
  1. Explain the concept simply.
  2. Open the listed code and walk through it line by line.
  3. Ask 2–3 interview-style questions and check the answers before moving on.
- Do not rewrite the code.

## 0. The big picture
**Flow:** question → pick relevant tables → LLM writes SQL as JSON → validate the SQL → run it read-only → if it fails, retry with an error hint → show the result.

**Start at:** `SQLAgent.ask()` in `src/agent_loop.py`. It calls everything else.

**Be able to:** draw this flow on a whiteboard in 1 minute.

## 1. Running an LLM locally
**Concepts:**
- Ollama and its local HTTP API (`/api/chat`).
- Quantization: a 4-bit GGUF file holds about 4.9 bits per weight, so the 3B model is about 1.9 GB.
- Why a 3B model fits in 4 GB of VRAM.
- Tokens, the context window (`NUM_CTX` 4096), and temperature.

**Code:**
- `src/config.py`: all settings.
- `src/llm_client.py` → `generate_sql()`.

## 2. Prompt design and structured output
**Concepts:**
- System prompt vs user message.
- Why we keep the rules short: a small model follows only a few rules well, and the context window is limited.
- JSON schema output: Ollama's `format` field, validated with a Pydantic model (`SQLResponse`).
- Few rules vs many rules.

**Code:** `src/llm_client.py`:
- `SYSTEM_PROMPT`
- `build_messages()`
- `SQLResponse`
- `discuss()` and `explain_result()`

## 3. Schema pruning (a lightweight form of RAG)
**Concepts:**
- Why we don't send the whole schema: tokens, and the model gets confused by extra tables.
- Scoring tables by keyword, stem and sample-value matches.
- Foreign-key expansion: also include the tables linked to the chosen ones.
- BFS to find bridge tables that connect the chosen tables.
- Recall vs precision when choosing what to keep.

**Code:** `src/schema_pruner.py`:
- `score_tables()`
- `select_tables()`
- `render()`
- `prune()`

## 4. Entity / name resolution
**Concepts:** matching "Rohit Sharma" to 'RG Sharma' by surname and initials; ranking candidates by how often foreign keys reference them.

**Known bug:** it also matches the last word of quoted titles. On the Chinook test, `'Let There Be Rock'` got matched to the wrong track. This is good to discuss in interviews as a lesson about testing on unseen data.

**Code:** `src/schema_pruner.py`:
- `lookup_names()`
- `name_match_score()`
- `annotate_question()`

## 5. SQL safety: AST validation
**Concepts:**
- Parsing SQL into an abstract syntax tree (AST) with `sqlglot`.
- Allow only one statement, and it must be a query.
- Block write operations and dangerous functions.
- Add `LIMIT` by editing the tree, not the string.
- Why string or regex checks are not safe enough.

**Code:** `src/ast_validator.py` → `validate_sql()`.

## 6. Safe execution
**Concepts:**
- Read-only SQLite connection (URI `mode=ro`).
- Query timeout using a progress handler.
- A cap on the number of rows returned.
- Errors are returned as data, not raised.

**Code:** `src/db_executor.py`:
- `connect_readonly()`
- `execute_query()`

## 7. The agent loop: self-correction
**Concepts:**
- The retry loop.
- Deterministic error hints, e.g. "column X is in table Y; join with ...".
- A set of SQL already tried, to avoid repeating the same query.
- Raising the temperature when the model repeats itself.
- Retrying once when the result is empty.
- Conversation memory: the last 3 turns.

**Code:** `src/agent_loop.py`:
- `ask()`
- `explain_error()`
- `join_clause()`
- `describe_sql()`

## 8. Talk-back modes
**Concepts:**
- `#sqlcode`, `#discuss` and `#both` tags.
- Why a tag chosen by the user instead of the model deciding: a 3B model routes questions unreliably.

**Code:** `src/agent_loop.py`:
- `parse_mode()`
- `chat()`
- `discuss()`

## 9. Uploads: CSV/Excel → SQLite, detecting keys
**Concepts:**
- Encoding and separator detection.
- Type inference, including dates.
- Choosing the primary key: values must be unique, and the name is ranked.
- Detecting foreign keys: needs a name hint AND at least 90% of values found in the other table.
- Why CSV files have no keys.

**Code:**
- `src/data_loader.py`:
  - `read_file()`
  - `write_database()`
- `src/schema_detector.py`:
  - `infer_column()`
  - `pick_primary_key()`
  - `detect_foreign_keys()`

## 10. Evaluation (most important for interviews)
**Concepts:**
- Execution accuracy: compare result values, not SQL text.
- Unordered vs ordered comparison.
- Checking the reference queries: no ties, results not empty.
- Benchmark overfitting: our cricket score was tuned on those exact 60 questions, so we tested on unseen Chinook.
- Run-to-run noise.

**Code:** `src/evaluate.py`:
- `results_match()`
- `check_gold()`
- `evaluate()`
- `summarize()`

**Data:** `data/benchmark_60.json`, `data/benchmark_chinook.json`; results in `results/`.

## 11. Fine-tuning with QLoRA (on Kaggle)
**Concepts:**
- LoRA: small trainable low-rank matrices; r=16 trains about 0.96% of the weights.
- QLoRA: the frozen base model is loaded in 4-bit NF4.
- Loss only on the answer tokens: prompt tokens are labelled -100.
- Train/test split by database, so the test uses unseen schemas.
- Merging LoRA into the model → GGUF → Ollama.

**Lesson:** fine-tuning copies the style of its training data.

| Run | Training data | Held-out | Cricket | Chinook (unseen) |
|---|---|---|---|---|
| 1 | gretel | 45% → 70% | 39 → 29 | 20 → 21 |
| 2 | Spider | Spider dev 64% → 74% | 39 → 22 | 20 → 23 |

Domain shift explains why each run improves on one test set and gets worse on another.

**Code:**
- `notebooks/make_spider_notebook.py`, which generates `finetune_qwen_spider.ipynb`
- `notebooks/spider_build.py`: builds training examples using the agent's own prompt code
- `models/Modelfile.spider`

## 12. The dashboard
**Concepts:**
- Streamlit's rerun model.
- `st.session_state`.
- Caching with `st.cache_resource`.
- Saved chats in SQLite.

**Code:**
- `app.py`:
  - `get_agent()`
  - `show_assistant()`
  - `open_chat()`
- `src/chat_store.py`

## Interview questions to practise
1. Walk me through what happens when a user asks a question.
2. How do you stop the model from running `DROP TABLE`? Why is an AST check better than a regex?
3. How do you decide which tables to send to the model?
4. Your fine-tuned model scored worse on cricket but better on Chinook. Why?
5. How did you measure accuracy, and why compare results instead of SQL text?
6. What is LoRA / QLoRA, and why does it fit on a free T4 GPU?
7. How does the agent recover from a failed query?
8. How do you find foreign keys in CSV files that have none?
9. What would you change with a bigger GPU or a bigger model?
10. What are the main limitations? Small-model reasoning, domain definitions (e.g. cricket "average"), the name-lookup bug, and run-to-run nondeterminism.

## Not built yet (good "next steps" answers)
- `api.py` with FastAPI.
- User-written column descriptions (a data dictionary) added to the prompt.
- A fix for the name-lookup bug.
- Mixed-domain fine-tuning.
