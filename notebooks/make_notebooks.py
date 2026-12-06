"""
Builds the fine-tuning notebooks from one source, so Kaggle and Colab differ
only in where the data comes from and where the results go.

    python notebooks/make_notebooks.py      # -> finetune_kaggle.ipynb, finetune_colab.ipynb
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q3 = '"' * 3


def build(target: str) -> dict:
    cells = []

    def md(s):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})

    def code(s):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": s.strip("\n").splitlines(keepends=True)})

    kaggle = target == "kaggle"

    # ── intro ────────────────────────────────────────────────────────────────
    intro = r"""
# resume-tailor: fine-tune your own bullet-rewriting model

Trains **Qwen3-4B** (Apache-2.0) with **LoRA** on the dataset the pipeline built, scores it
**before and after** with the same rules the data was filtered by, and exports a **GGUF**
file you can run with Ollama on your Mac or the Oracle VM.

**Before running**
"""
    if kaggle:
        intro += r"""
1. On your Mac: `p export && p bundle`. This makes `datasets/kaggle_upload.zip`.
2. Kaggle → *Datasets* → *New dataset* → upload that zip. **Keep it Private** (it contains job titles taken from LinkedIn posts).
3. In this notebook: *Add Input* → your dataset. *Settings* → **Accelerator: GPU T4 x2**, **Internet: On** (needs a phone-verified account).
4. *Run all*. Expect about 20–40 min for a few hundred examples.

At the end, download `resume-tailor-gguf.zip` from the *Output* panel.
"""
    else:
        intro += r"""
1. On your Mac: `p export && p bundle`, then copy `datasets/kaggle_upload.zip` to `kaggle_upload_<RUN>.zip`
   (RUN is set in the first data cell, currently `v2`).
2. Put that zip in your **Google Drive** at `MyDrive/resume-tailor/kaggle_upload_v2.zip`
   (or skip this and upload it when the first cell asks).
3. *Runtime → Change runtime type → **T4 GPU***.
4. *Runtime → Run all*. Allow the Google Drive access prompt. Expect about 20–40 min.

The results are saved to `MyDrive/resume-tailor/output-v2/` (`resume-tailor-gguf.zip`, about 2.5 GB),
so they survive the runtime being recycled. If Drive won't mount, the notebook carries on without it:
it asks for the zip and downloads the results through the browser at the end. Free Colab sessions can disconnect if the tab sits idle
for a long time, so keep the tab open.
"""
    md(intro)

    # ── install ──────────────────────────────────────────────────────────────
    code(r"""
%%capture
# Unsloth: 2x faster LoRA training in 4-bit, fits the free T4.
!pip install -q unsloth
""")

    md("## 1. Config and data")

    if kaggle:
        locate = r"""
# Find the uploaded bundle wherever Kaggle mounted it.
roots = [p for p in glob.glob("/kaggle/input/**/data/train.jsonl", recursive=True)]
assert roots, "Attach the kaggle_upload dataset via 'Add Input'."
BUNDLE = os.path.dirname(os.path.dirname(roots[0]))
OUT_DIR = "."                      # Kaggle's Output panel shows /kaggle/working
"""
    else:
        locate = r"""
# Drive keeps the zip and the results across sessions. If mounting fails
# (several Google accounts in one browser, blocked pop-up), fall back to
# uploading the zip now and downloading the results at the end.
import shutil, zipfile
from google.colab import files
RUN = "v2"                        # names the input zip and the output folder, so runs don't overwrite each other
DRIVE_DIR = "/content/drive/MyDrive/resume-tailor"
try:
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs(DRIVE_DIR, exist_ok=True)
    USE_DRIVE = True
except Exception as e:
    print(f"Google Drive not mounted ({e}). Continuing without it: results will download at the end.")
    USE_DRIVE = False

zip_path = os.path.join(DRIVE_DIR if USE_DRIVE else "/content", f"kaggle_upload_{RUN}.zip")
if not os.path.exists(zip_path):
    print(f"Choose datasets/kaggle_upload_{RUN}.zip from your Mac:")
    up = files.upload()
    shutil.move(next(iter(up)), zip_path)
BUNDLE = "/content/bundle"
shutil.rmtree(BUNDLE, ignore_errors=True)
zipfile.ZipFile(zip_path).extractall(BUNDLE)
OUT_DIR = os.path.join(DRIVE_DIR, f"output-{RUN}") if USE_DRIVE else f"/content/output-{RUN}"
os.makedirs(OUT_DIR, exist_ok=True)
for split in ("train", "val", "test"):   # check these match what `p export` printed
    print(split, sum(1 for _ in open(os.path.join(BUNDLE, "data", f"{split}.jsonl"))))

import torch
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> T4 GPU, then run again."
"""

    code(r"""
import glob, json, os, sys

BASE_MODEL  = "unsloth/Qwen3-4B"   # Apache-2.0. Smaller/faster option: "unsloth/Qwen3-1.7B"
MAX_SEQ     = 2048                 # our prompts are ~500 tokens, replies ~200
EPOCHS      = 2                  # v1 (3 epochs): val loss was lowest after epoch 1
LR          = 2e-4
LORA_R      = 16
EVAL_LIMIT  = 60                   # test examples scored before/after (each takes a few seconds)
""" + locate + r"""
sys.path.insert(0, os.path.join(BUNDLE, "code"))
from resume_tailor.pipeline.evaluate import evaluate   # same rules as the pipeline's filter

def read(name):
    with open(os.path.join(BUNDLE, "data", f"{name}.jsonl")) as f:
        return [json.loads(l) for l in f if l.strip()]

train, val, test = read("train"), read("val"), read("test")
print(f"bundle: {BUNDLE}\ntrain {len(train)} | val {len(val)} | test {len(test)}")
print(train[0]["messages"][1]["content"][:400])
""")

    md("## 2. Load the base model (4-bit) and add LoRA adapters")

    code(r"""
from unsloth import FastLanguageModel
import torch

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL, max_seq_length=MAX_SEQ, load_in_4bit=True, dtype=None,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R, lora_alpha=LORA_R, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=3407,
)
""")

    md(r"""
## 3. Format examples

The training text is built as *(exact inference prompt)* + *(answer)*, so the model is trained
on precisely the prefix it will see at inference, including Qwen3's "no thinking" marker.
""")

    code(r"""
def chat_prompt(messages):
    # The prompt exactly as inference will send it: system + user, thinking off.
    try:
        return tokenizer.apply_chat_template(messages[:2], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)

END = "<|im_end|>"

def to_text(ex):
    return {"text": chat_prompt(ex["messages"]) + ex["messages"][2]["content"] + END + "\n"}

from datasets import Dataset
train_ds = Dataset.from_list(train).map(to_text, remove_columns=["id", "messages"])
val_ds   = Dataset.from_list(val).map(to_text, remove_columns=["id", "messages"])
print(train_ds[0]["text"][-700:])
""")

    md("## 4. Baseline: the base model before any training")

    code(r"""
def make_generate(max_new_tokens=400):
    def generate(messages):
        inputs = tokenizer(chat_prompt(messages), return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return generate

def show(name, r):
    print(f"{name:>10}: json ok {r['json_ok']:.0%} | passes filter {r['pass_rate']:.0%} | "
          f"skills surfaced/example {r['surfaced_per_example']} (teacher {r['teacher_surfaced_per_example']})")

# LoRA starts at zero, so this is exactly the base model.
FastLanguageModel.for_inference(model)
before = evaluate(test, make_generate(), limit=EVAL_LIMIT)
show("before", before)
""")

    md("## 5. Train (only the answer tokens are learned, not the prompt)")

    code(r"""
import inspect
from trl import SFTTrainer, SFTConfig
from unsloth import is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only

FastLanguageModel.for_training(model)

params = inspect.signature(SFTConfig.__init__).parameters   # TRL renames args between versions
cfg = dict(
    dataset_text_field="text",
    per_device_train_batch_size=2, gradient_accumulation_steps=4,
    num_train_epochs=EPOCHS, learning_rate=LR, warmup_steps=5,
    lr_scheduler_type="linear", weight_decay=0.01, optim="adamw_8bit",
    logging_steps=5, save_strategy="no", seed=3407, output_dir="outputs", report_to="none",
    fp16=not is_bfloat16_supported(), bf16=is_bfloat16_supported(),
)
cfg["max_seq_length" if "max_seq_length" in params else "max_length"] = MAX_SEQ
cfg["eval_strategy" if "eval_strategy" in params else "evaluation_strategy"] = "epoch" if len(val_ds) else "no"

trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=train_ds,
                     eval_dataset=val_ds if len(val_ds) else None, args=SFTConfig(**cfg))
trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                  response_part="<|im_start|>assistant\n")
stats = trainer.train()
print(stats)
""")

    md("## 6. After training: same test set, same rules")

    code(r"""
FastLanguageModel.for_inference(model)
after = evaluate(test, make_generate(), limit=EVAL_LIMIT)
show("before", before)
show("after", after)
""")

    code(r"""
# A few side-by-side examples: original -> your model.
for r in after["rows"][:5]:
    print("JOB:", r["task"]["job_title"][:80], "| wanted:", ", ".join(r["task"]["wanted"][:6]))
    for b, o in zip(r["task"]["bullets"], r["output"] or []):
        if o != b["text"]:
            print("  -", b["text"]); print("  +", o)
    if r["reasons"]:
        print("  REJECTED:", r["reasons"][:2])
    print()
""")

    md(r"""
## 7. Export

- `lora/`: the small adapter (tens of MB), kept to train further later
- `*.gguf`: merged 4-bit model (about 2.5 GB) for Ollama / llama.cpp
- `Modelfile`: uses the **exact** prompt suffix from training, so Ollama runs the model the way it learned
""")

    done = ("print('Download resume-tailor-gguf.zip from the Output panel.')" if kaggle else r"""
if USE_DRIVE:
    print(f'Saved to Google Drive: MyDrive/resume-tailor/output-{RUN}/')
else:
    # Browser downloads: small files first so the numbers are safe even if the big one stalls.
    for name in ("eval.json", "resume-tailor-lora.zip", "resume-tailor-gguf.zip"):
        files.download(os.path.join(OUT_DIR, name))
""")
    code(r"""
import shutil, pathlib

# Eval numbers first, so they are kept even if the export below runs out of time or disk.
summary = lambda r: {k: v for k, v in r.items() if k != "rows"}
pathlib.Path(OUT_DIR, "eval.json").write_text(json.dumps(
    {"base_model": BASE_MODEL, "epochs": EPOCHS, "before": summary(before), "after": summary(after)}, indent=1))

model.save_pretrained("lora"); tokenizer.save_pretrained("lora")
shutil.make_archive(os.path.join(OUT_DIR, "resume-tailor-lora"), "zip", "lora")
model.save_pretrained_gguf("gguf", tokenizer, quantization_method="q4_k_m")

# Unsloth's output folder varies by version ("gguf/", "gguf_gguf/"); match the quantised file by name.
cands = [p for p in glob.glob("**/*.gguf", recursive=True) if "q4_k_m" in p.lower()]
assert cands, f"no q4_k_m GGUF found; .gguf files: {glob.glob('**/*.gguf', recursive=True)}"
gguf = max(cands, key=os.path.getmtime)
out = pathlib.Path("resume-tailor-gguf"); out.mkdir(exist_ok=True)
shutil.move(gguf, out / "resume-tailor.gguf")

# What follows "<|im_start|>assistant\n" at inference (e.g. the empty think block).
probe = chat_prompt([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}])
suffix = probe.split("<|im_start|>assistant\n")[-1]
Q3 = '"' * 3   # Ollama's TEMPLATE block delimiter
(out / "Modelfile").write_text(
    'FROM ./resume-tailor.gguf\n'
    'TEMPLATE ' + Q3 + '{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n'
    '{{ end }}<|im_start|>assistant\n' + suffix + Q3 + '\n'
    'PARAMETER stop "<|im_end|>"\n'
    'PARAMETER temperature 0\n'
    f'PARAMETER num_ctx {MAX_SEQ}\n'
)
shutil.copy(pathlib.Path(OUT_DIR, "eval.json"), out / "eval.json")
shutil.make_archive(os.path.join(OUT_DIR, "resume-tailor-gguf"), "zip", out)
""" + done + r"""
print(open(out / "Modelfile").read())
""")

    md(r"""
## 8. Run it on your Mac

```bash
unzip resume-tailor-gguf.zip -d resume-tailor-model && cd resume-tailor-model
ollama create resume-tailor -f Modelfile
```

Then score it locally on the same test set with the same rules:

```bash
cd ~/Desktop/letsgo/resume-tailor
p() { .venv/bin/python -m resume_tailor.pipeline "$@"; }
p eval --model resume-tailor --limit 60            # your model
p eval --model qwen3:8b --think-off --limit 60     # the teacher, for comparison
```

If *after* beats *before* clearly on **passes filter** and **skills surfaced**, it's working.
Otherwise: more or cleaner data first, then more epochs.
""")

    meta = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    if kaggle:
        meta["kaggle"] = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}
    else:
        meta["accelerator"] = "GPU"
        meta["colab"] = {"provenance": [], "gpuType": "T4"}
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    for target in ("kaggle", "colab"):
        path = HERE / f"finetune_{target}.ipynb"
        nb = build(target)
        path.write_text(json.dumps(nb, indent=1) + "\n")
        print(f"{path.name}: {len(nb['cells'])} cells")
