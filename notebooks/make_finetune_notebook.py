"""Builds notebooks/finetune_qwen_qlora.ipynb with SYSTEM_PROMPT copied from src/llm_client.py.
Re-run after changing the prompt:  python notebooks/make_finetune_notebook.py .
"""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT))
from src.llm_client import SYSTEM_PROMPT  # noqa: E402

cells = []
md = lambda s: cells.append(("markdown", s.strip("\n")))
code = lambda s: cells.append(("code", s.strip("\n")))

md("""
# Fine-tune Qwen2.5-Coder-3B for text-to-SQL (QLoRA, Kaggle T4)

**What this does**
1. Builds training data from `gretelai/synthetic_text_to_sql`: keeps only queries that **really run in SQLite** and return rows, and formats each one **exactly** like the prompts our agent sends (same system prompt, same schema layout, same `{"reasoning", "sql"}` answer).
2. Measures the base model on held-out examples.
3. Trains a LoRA adapter on the 4-bit model (QLoRA): only ~1% of the weights are trained, so it fits a 16 GB T4.
4. Measures again, then merges the adapter and converts to **GGUF Q4_K_M**, the format Ollama runs on the laptop.

**Kaggle setup:** Settings -> Accelerator **GPU T4 x2**, Internet **On** (needs a phone-verified account). Then *Run All*.
Expected time: ~10 min data + ~15 min evals + **~1.5-3 h training** + ~15 min conversion.
The first training log lines show seconds per step; lower `N_TRAIN` if it is too slow.

The cricket benchmark questions are never used here: examples mentioning cricket words are dropped, so the benchmark stays a fair test.
""")

code(r'''
# Use one GPU: a 4-bit model on two GPUs makes the Trainer try DataParallel, which fails.
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

!pip install -q -U transformers peft accelerate bitsandbytes datasets sqlglot

import importlib.metadata as md
for p in ["torch", "transformers", "peft", "accelerate", "bitsandbytes", "datasets", "sqlglot"]:
    print(f"{p:14} {md.version(p)}")
''')

code(f'''
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"   # the same model Ollama runs as qwen2.5-coder:3b
N_TRAIN = 6000        # training examples (~1.5-3 h on a T4); lower this if steps are slow
N_EVAL = 100          # held-out examples scored before and after training
MAX_LEN = 1024        # longest example in tokens (longer ones are dropped)
SEED = 42
OUT = Path("/kaggle/working")

# Copied from src/llm_client.py. Training prompts must match what the agent sends.
SYSTEM_PROMPT = {json.dumps(SYSTEM_PROMPT)}
''')

md("""
## 1. Training data

`gretelai/synthetic_text_to_sql` rows hold `sql_prompt` (question), `sql_context` (CREATE TABLE + INSERT),
`sql` and `sql_explanation`. For each row we:
- build the tables in an in-memory SQLite database (every table must hold data) and run the SQL: it must be one SELECT that **runs and returns rows**
  (drops dialect-specific SQL our executor would reject);
- render the schema like our pruner does: `CREATE TABLE ...;` then `/* 2 example rows: ... */`;
- use the first two sentences of the explanation as `reasoning`.

Harder queries (joins, subqueries, window functions) are kept more often than basic ones: those are where the base model fails.
""")

code(r'''
import json, random, re, sqlite3
import sqlglot
from sqlglot import exp

BLOCKED = re.compile(r"cricket|wicket|batsm|batter|bowler|innings", re.I)   # keep the benchmark unseen
KEEP_BASIC = 0.4      # share of 'basic SQL' rows kept; harder rows are always kept


def build_db(context: str) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(context)
    return conn


def render_schema(conn: sqlite3.Connection) -> str:
    """Same layout as SchemaPruner.render in the agent."""
    parts = []
    for name, ddl in conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table'"):
        cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{name}")')]
        rows = conn.execute(f'SELECT * FROM "{name}" LIMIT 2').fetchall()
        block = [ddl.strip() + ";"]
        if rows:
            block.append(f"/* {len(rows)} example rows:")
            block.append(" | ".join(cols))
            block += [" | ".join("NULL" if v is None else str(v) for v in r) for r in rows]
            block.append("*/")
        parts.append("\n".join(block))
    return "\n\n".join(parts)


def short_reasoning(text: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return " ".join(sentences[:2])[:300]


def make_example(row: dict) -> dict | None:
    question, context = row["sql_prompt"].strip(), row["sql_context"]
    sql = row["sql"].strip().rstrip(";").strip()
    if BLOCKED.search(question + " " + context):
        return None
    try:
        trees = sqlglot.parse(sql, read="sqlite")
        if len(trees) != 1 or not isinstance(trees[0], exp.Query):
            return None
        conn = build_db(context)
        tables = [n for (n,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        if not all(conn.execute(f'SELECT 1 FROM "{n}" LIMIT 1').fetchone() for n in tables):
            return None                      # empty tables: COUNT(*) = 0 would "pass" without testing anything
        rows = conn.execute(sql).fetchall()
        schema = render_schema(conn)
    except Exception:
        return None
    if not rows or all(v is None for r in rows for v in r):
        return None
    return {"question": question, "schema": schema, "sql": sql, "context": context,
            "reasoning": short_reasoning(row["sql_explanation"]), "complexity": row["sql_complexity"]}


def prompt_messages(ex: dict) -> list[dict]:
    """Same as build_messages() in src/llm_client.py (no history, no failed attempts)."""
    user = f"### Database schema\n{ex['schema']}\n\n### Question\n{ex['question']}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def answer_text(ex: dict) -> str:
    # Same key order as the SQLResponse schema the agent forces: reasoning, then sql.
    return json.dumps({"reasoning": ex["reasoning"], "sql": ex["sql"]})


def collect(rows, n_needed: int, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    out, seen = [], set()
    for i in order:
        row = rows[i]
        if row["sql_complexity"] == "basic SQL" and rng.random() > KEEP_BASIC:
            continue
        key = row["sql_prompt"].strip().lower()
        if key in seen:
            continue
        ex = make_example(row)
        if ex:
            seen.add(key)
            out.append(ex)
            if len(out) >= n_needed:
                break
    return out
''')

code(r'''
from collections import Counter
from datasets import load_dataset

raw = load_dataset("gretelai/synthetic_text_to_sql", split="train")
raw = raw.filter(lambda r: r["sql_task_type"] in ("analytics and reporting", "data retrieval"))
print(f"{len(raw):,} read-only rows to choose from")

examples = collect(raw, N_TRAIN + N_EVAL)
random.Random(SEED).shuffle(examples)
eval_set, train_set = examples[:N_EVAL], examples[N_EVAL:]
print(f"train {len(train_set):,}  eval {len(eval_set):,}")
print(Counter(e["complexity"] for e in train_set).most_common())

print("\n--- one training example, as the model will see it ---")
for m in prompt_messages(train_set[0]):
    print(f"[{m['role']}]\n{m['content'][:1200]}\n")
print(f"[assistant]\n{answer_text(train_set[0])}")
''')

md("""
## 2. Tokenize, and train only on the answer

The loss is computed **only on the assistant's answer**: prompt tokens get the label `-100`, which the loss ignores.
Otherwise the model would spend its capacity learning to reproduce schemas and the system prompt.
""")

code(r'''
import torch
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODEL_ID)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def encode(ex: dict) -> dict | None:
    msgs = prompt_messages(ex)
    prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full_text = tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer_text(ex)}], tokenize=False)
    if not full_text.startswith(prompt_text):
        return None
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
    if full_ids[:len(prompt_ids)] != prompt_ids or len(full_ids) > MAX_LEN:
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels}


train_data = [e for e in (encode(x) for x in train_set) if e]
lengths = sorted(len(e["input_ids"]) for e in train_data)
print(f"{len(train_data):,} training examples kept "
      f"(tokens: median {lengths[len(lengths) // 2]}, max {lengths[-1]})")


def collate(batch: list[dict]) -> dict:
    n = max(len(b["input_ids"]) for b in batch)
    pad = lambda seq, value: seq + [value] * (n - len(seq))
    return {
        "input_ids": torch.tensor([pad(b["input_ids"], tok.pad_token_id) for b in batch]),
        "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
        "attention_mask": torch.tensor([pad([1] * len(b["input_ids"]), 0) for b in batch]),
    }
''')

md("""
## 3. Load the model in 4-bit and score the base model

Scoring = **execution accuracy**, like `src/evaluate.py`: run the generated SQL and the reference SQL on the example's
own tables and compare the rows (order ignored, numbers rounded to 1 decimal).
""")

code(r'''
from collections import Counter
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16,   # T4 has no bfloat16
                         bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb,
                                             device_map={"": 0}, dtype=torch.float16)
print(f"GPU memory after loading: {torch.cuda.memory_allocated() / 1e9:.1f} GB")


def norm(v):
    if isinstance(v, (int, float)):
        return round(float(v), 1)
    return v


def generate_sql(ex: dict) -> str | None:
    prompt = tok.apply_chat_template(prompt_messages(ex), tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=300, do_sample=False, pad_token_id=tok.pad_token_id)
    text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    try:
        return json.loads(text)["sql"]
    except Exception:
        m = re.search(r'"sql"\s*:\s*"((?:[^"\\]|\\.)*)"', text)   # salvage a cut-off JSON
        return json.loads(f'"{m.group(1)}"') if m else None


def score(examples: list[dict], label: str) -> float:
    model.eval()
    correct = 0
    for i, ex in enumerate(examples, 1):
        sql = generate_sql(ex)
        ok = False
        if sql:
            try:
                conn = build_db(ex["context"])
                gold = Counter(tuple(map(norm, r)) for r in conn.execute(ex["sql"]).fetchall())
                pred = Counter(tuple(map(norm, r)) for r in conn.execute(sql).fetchall())
                ok = gold == pred
            except Exception:
                ok = False
        correct += ok
        if i % 25 == 0:
            print(f"  {label}: {i}/{len(examples)}  running accuracy {correct / i:.0%}")
    acc = correct / len(examples)
    print(f"{label}: {correct}/{len(examples)} = {acc:.0%}")
    return acc


base_acc = score(eval_set, "base model")
''')

md("""
## 4. Attach LoRA and train

QLoRA = the base weights stay frozen in 4-bit; small trainable matrices (LoRA, rank 16) are added to every attention
and MLP projection. Only those (~30M parameters, ~1% of the model) are trained.
""")

code(r'''
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments

model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)
model.print_trainable_parameters()

args = TrainingArguments(
    output_dir=str(OUT / "checkpoints"),
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,          # 2 x 8 = 16 examples per optimizer step
    num_train_epochs=1,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=20,
    logging_steps=10,
    save_steps=100,
    save_total_limit=2,
    fp16=True,
    optim="paged_adamw_8bit",
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    remove_unused_columns=False,
    report_to="none",
    seed=SEED,
)
trainer = Trainer(model=model, args=args, train_dataset=train_data, data_collator=collate)
model.config.use_cache = False               # needed with gradient checkpointing
has_checkpoint = any((OUT / "checkpoints").glob("checkpoint-*"))
trainer.train(resume_from_checkpoint=has_checkpoint or None)
''')

code(r'''
model.config.use_cache = True
tuned_acc = score(eval_set, "fine-tuned")
print(f"\nHeld-out execution accuracy: base {base_acc:.0%} -> fine-tuned {tuned_acc:.0%}")

model.save_pretrained(OUT / "adapter")       # LoRA weights only, ~100 MB
tok.save_pretrained(OUT / "adapter")
json.dump({"base": base_acc, "fine_tuned": tuned_acc, "n_train": len(train_data), "n_eval": len(eval_set)},
          open(OUT / "heldout_scores.json", "w"), indent=2)
''')

md("""
## 5. Merge and convert to GGUF for Ollama

Merging adds the LoRA matrices into the normal weights (done on CPU in fp16). llama.cpp then converts the merged model to
GGUF and compresses it to **Q4_K_M**, the same 4-bit format as Ollama's `qwen2.5-coder:3b`, so the comparison on the laptop is fair.
""")

code(r'''
import gc
from peft import PeftModel

del trainer, model
gc.collect()
torch.cuda.empty_cache()

base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True)
merged = PeftModel.from_pretrained(base, OUT / "adapter").merge_and_unload()
merged.save_pretrained(OUT / "merged", safe_serialization=True)
tok.save_pretrained(OUT / "merged")
del base, merged
gc.collect()
print("merged model saved")
''')

code(r'''
!git clone --depth 1 https://github.com/ggml-org/llama.cpp /kaggle/temp/llama.cpp
!pip install -q sentencepiece
!python /kaggle/temp/llama.cpp/convert_hf_to_gguf.py /kaggle/working/merged --outtype f16 --outfile /kaggle/temp/qwen-sql-3b-f16.gguf
!cmake -S /kaggle/temp/llama.cpp -B /kaggle/temp/llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF > /dev/null
!cmake --build /kaggle/temp/llama.cpp/build --target llama-quantize -j 4 > /dev/null
!/kaggle/temp/llama.cpp/build/bin/llama-quantize /kaggle/temp/qwen-sql-3b-f16.gguf /kaggle/working/qwen-sql-3b-q4_k_m.gguf Q4_K_M

# Keep the output small: the GGUF, the LoRA adapter and the scores. Drop the 6 GB merged copy and checkpoints.
!rm -rf /kaggle/working/merged /kaggle/working/checkpoints
!ls -lh /kaggle/working
''')

md("""
## 6. Run it on the laptop

1. Kaggle: right panel -> **Output** -> download `qwen-sql-3b-q4_k_m.gguf` (~1.9 GB) into the project's `models/` folder.
2. In the project folder (PowerShell):
   ```
   ollama show qwen2.5-coder:3b --modelfile > models\\Modelfile
   ```
   Open `models\\Modelfile` and replace the line starting with `FROM` by `FROM ./qwen-sql-3b-q4_k_m.gguf`
   (this keeps the same chat template and settings as the base model).
3. ```
   ollama create qwen-sql-ft -f models\\Modelfile
   python -m src.evaluate --model qwen-sql-ft
   ```
The benchmark result goes next to the base model's 39/60 in `results/`.
""")

nb = {
    "cells": [
        {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
         **({"outputs": [], "execution_count": None} if t == "code" else {})}
        for t, s in cells
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}, "accelerator": "GPU"},
    "nbformat": 4, "nbformat_minor": 5,
}
out = ROOT / "notebooks" / "finetune_qwen_qlora.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote {out} ({len(cells)} cells)")
