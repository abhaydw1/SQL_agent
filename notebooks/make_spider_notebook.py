"""Builds notebooks/finetune_qwen_spider.ipynb (fine-tune run 2: Spider).
The notebook carries the agent's own code (src/*.py + notebooks/spider_build.py), so training prompts are built by
the real SchemaPruner and build_messages: identical to what the agent sends on the laptop.
Re-run after changing any of those files:  python notebooks/make_spider_notebook.py .
"""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
AGENT_FILES = ["__init__.py", "config.py", "db_executor.py", "ast_validator.py",
               "schema_pruner.py", "llm_client.py", "agent_loop.py"]
files = {f"src/{n}": (ROOT / "src" / n).read_text(encoding="utf-8") for n in AGENT_FILES}
files["spider_build.py"] = (ROOT / "notebooks" / "spider_build.py").read_text(encoding="utf-8")

cells = []
md = lambda s: cells.append(("markdown", s.strip("\n")))
code = lambda s: cells.append(("code", s.strip("\n")))

md("""
# Fine-tune run 2: Qwen2.5-Coder-3B on Spider (QLoRA, Kaggle T4)

**Why a second run:** run 1 (gretel synthetic data) went 45% -> 70% on its own held-out set but **dropped from 39/60 to
29/60 on the cricket benchmark**: it learned short single-table SQL and stopped joining tables.

**What changes here**
1. **Spider** (Yale): ~8,700 human-written questions over 140 real multi-table databases. Kept only queries that run
   and return rows (~4,300; ~1/3 with JOINs, ~1/4 with GROUP BY).
2. Prompts are built by **the agent's own code** (pruner picks the tables, same values lines, same question annotation).
3. ~11% of examples are **retries**: a broken query (column taken from the wrong joined table), the real SQLite error
   and the agent's hint, then the corrected SQL. Run 1 had none, so it ignored hints.
4. Lower learning rate (1e-4, was 2e-4) so it forgets less of what it already knew.
5. Held-out score = **Spider dev**: 20 databases never seen in training.

**Kaggle setup:** Accelerator **GPU T4 x2**, Internet **On**, then *Save Version -> Save & Run All*.
Expected: ~5 min data, ~20 min evals, **~2-3 h training**, ~15 min conversion.

Data: Spider (Yu et al., 2018, CC BY-SA 4.0), SQLite files from the `HAL-9001/spider-databases` mirror, checked by SHA-256.
""")

code(r'''
# One GPU: a 4-bit model on two GPUs makes the Trainer try DataParallel, which fails.
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

!pip install -q -U transformers peft accelerate bitsandbytes datasets sqlglot huggingface_hub

import importlib.metadata as md
for p in ["torch", "transformers", "peft", "accelerate", "bitsandbytes", "sqlglot", "sqlalchemy", "pydantic"]:
    print(f"{p:14} {md.version(p)}")
''')

code(r'''
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"   # the same model Ollama runs as qwen2.5-coder:3b
N_TRAIN = 5000        # cap; Spider gives ~4,300 usable examples
N_EVAL = 100          # Spider dev examples scored before and after training
MAX_LEN = 2048        # longest example in tokens (~5% longer ones dropped)
P_RETRY = 0.6         # chance a multi-table example becomes a "fix the failed query" example
LR = 1e-4
SEED = 42
OUT = Path("/kaggle/working")
WORK = Path("/kaggle/temp")
''')

md("""
## 1. The agent's code

These are the project's `src/` files (pruner, validator, executor, prompt builder) plus `spider_build.py`,
written out here so the notebook needs nothing from the laptop.
""")

code("FILES = " + json.dumps(files) + r'''

AGENT = WORK / "agent"
for name, text in FILES.items():
    path = AGENT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

import sys, warnings
sys.path.insert(0, str(AGENT))
warnings.filterwarnings("ignore")          # SQLAlchemy complains about a few odd Spider schemas
import spider_build as sb
from src.llm_client import SYSTEM_PROMPT
print(SYSTEM_PROMPT[:200], "...")
''')

md("""
## 2. Training data from Spider
""")

code(r'''
import hashlib, json, random, zipfile
from collections import Counter
from huggingface_hub import hf_hub_download

zip_path = hf_hub_download("HAL-9001/spider-databases", "spider_data.zip", repo_type="dataset")
digest = hashlib.sha256(open(zip_path, "rb").read()).hexdigest()
assert digest == "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b", digest
zipfile.ZipFile(zip_path).extractall(WORK)
SPIDER = WORK / "spider_data"

train_set = sb.build(SPIDER, ["train_spider.json", "train_others.json"], N_TRAIN, seed=SEED, p_retry=P_RETRY)
eval_set = sb.build(SPIDER, ["dev.json"], N_EVAL, seed=SEED)
print(f"train {len(train_set):,} from {len({e['db_id'] for e in train_set})} databases;  eval {len(eval_set)}")
print(f"  with JOIN {sum(' JOIN ' in e['sql'].upper() for e in train_set):,}   "
      f"GROUP BY {sum('GROUP BY' in e['sql'].upper() for e in train_set):,}   retries {sum(e['retry'] for e in train_set):,}")
assert not {e['db_id'] for e in train_set} & {e['db_id'] for e in eval_set}, "dev databases leaked into training"

ex = next(e for e in train_set if e["retry"])
print("\n--- one retry example, as the model will see it (end of the prompt) ---")
print(ex["messages"][1]["content"][-1500:])
print(f"\n[assistant]\n{ex['answer']}")
''')

md("""
## 3. Tokenize, and train only on the answer

Prompt tokens get the label `-100`, so the loss counts only the assistant's JSON answer.
""")

code(r'''
import torch
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODEL_ID)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def encode(ex: dict) -> dict | None:
    msgs = ex["messages"]
    prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full_text = tok.apply_chat_template(msgs + [{"role": "assistant", "content": ex["answer"]}], tokenize=False)
    if not full_text.startswith(prompt_text):
        return None
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
    if full_ids[:len(prompt_ids)] != prompt_ids or len(full_ids) > MAX_LEN:
        return None
    return {"input_ids": full_ids, "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]}


train_data = [e for e in (encode(x) for x in train_set) if e]
train_data.sort(key=lambda e: len(e["input_ids"]))      # similar lengths per batch = less padding
random.Random(SEED).shuffle(chunks := [train_data[i:i + 16] for i in range(0, len(train_data), 16)])
train_data = [e for c in chunks for e in c]              # shuffled in blocks of 16, lengths stay close
lengths = sorted(len(e["input_ids"]) for e in train_data)
print(f"{len(train_data):,} training examples kept (tokens: median {lengths[len(lengths) // 2]}, max {lengths[-1]})")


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
## 4. Load the model in 4-bit and score the base model on Spider dev

Execution accuracy: run the generated SQL and the reference SQL on the example's database and compare rows
(order ignored, numbers rounded to 1 decimal). Both go through the agent's validator (same LIMIT).
""")

code(r'''
import re
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16,   # T4 has no bfloat16
                         bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb,
                                             device_map={"": 0}, dtype=torch.float16)
print(f"GPU memory after loading: {torch.cuda.memory_allocated() / 1e9:.1f} GB")


def norm(v):
    return round(float(v), 1) if isinstance(v, (int, float)) else v


def generate_sql(ex: dict) -> str | None:
    prompt = tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=400, do_sample=False, pad_token_id=tok.pad_token_id)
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
        db = sb.agent_for(SPIDER, ex["db_id"]).db_path
        sql = generate_sql(ex)
        ok = False
        if sql:
            gold, _ = sb.run(ex["sql"], db)
            pred, _ = sb.run(sql, db)
            ok = bool(pred and pred.ok and gold and gold.ok and
                      Counter(tuple(map(norm, r)) for r in gold.rows) == Counter(tuple(map(norm, r)) for r in pred.rows))
        correct += ok
        if i % 25 == 0:
            print(f"  {label}: {i}/{len(examples)}  running accuracy {correct / i:.0%}")
    acc = correct / len(examples)
    print(f"{label}: {correct}/{len(examples)} = {acc:.0%}")
    return acc


base_acc = score(eval_set, "base model")
''')

md("""
## 5. Attach LoRA and train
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
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_steps=15,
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


class InOrderTrainer(Trainer):
    """Keep our block-shuffled order (examples of similar length batched together)."""
    def _get_train_sampler(self, *args, **kwargs):
        return torch.utils.data.SequentialSampler(self.train_dataset)


trainer = InOrderTrainer(model=model, args=args, train_dataset=train_data, data_collator=collate)
model.config.use_cache = False               # needed with gradient checkpointing
has_checkpoint = any((OUT / "checkpoints").glob("checkpoint-*"))
trainer.train(resume_from_checkpoint=has_checkpoint or None)
''')

code(r'''
model.config.use_cache = True
tuned_acc = score(eval_set, "fine-tuned")
print(f"\nSpider dev execution accuracy: base {base_acc:.0%} -> fine-tuned {tuned_acc:.0%}")

model.save_pretrained(OUT / "adapter")       # LoRA weights only, ~100 MB
tok.save_pretrained(OUT / "adapter")
json.dump({"base": base_acc, "fine_tuned": tuned_acc, "n_train": len(train_data), "n_eval": len(eval_set)},
          open(OUT / "heldout_scores.json", "w"), indent=2)
''')

md("""
## 6. Merge and convert to GGUF Q4_K_M for Ollama
""")

code(r'''
import gc
from peft import PeftModel

del trainer, model
gc.collect()
torch.cuda.empty_cache()

base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True)
merged = PeftModel.from_pretrained(base, OUT / "adapter").merge_and_unload()
merged.save_pretrained(WORK / "merged", safe_serialization=True)
tok.save_pretrained(WORK / "merged")
del base, merged
gc.collect()
print("merged model saved")
''')

code(r'''
!git clone --depth 1 https://github.com/ggml-org/llama.cpp /kaggle/temp/llama.cpp
!pip install -q sentencepiece
!python /kaggle/temp/llama.cpp/convert_hf_to_gguf.py /kaggle/temp/merged --outtype f16 --outfile /kaggle/temp/qwen-sql-spider-f16.gguf
!cmake -S /kaggle/temp/llama.cpp -B /kaggle/temp/llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF > /dev/null
!cmake --build /kaggle/temp/llama.cpp/build --target llama-quantize -j 4 > /dev/null
!/kaggle/temp/llama.cpp/build/bin/llama-quantize /kaggle/temp/qwen-sql-spider-f16.gguf /kaggle/working/qwen-sql-spider-q4_k_m.gguf Q4_K_M

!rm -rf /kaggle/working/checkpoints
!ls -lh /kaggle/working
''')

md("""
## 7. On the laptop

1. Download `qwen-sql-spider-q4_k_m.gguf` (~1.9 GB) from the Output tab into the project's `models/` folder.
2. Tell Claude "downloaded": it registers it in Ollama as `qwen-sql-spider` and runs the cricket benchmark
   (base 39/60, run 1 29/60).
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
out = ROOT / "notebooks" / "finetune_qwen_spider.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote {out} ({len(cells)} cells, {out.stat().st_size // 1024} KB)")
