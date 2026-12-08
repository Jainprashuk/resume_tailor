# resume-tailor

Tailors a structured resume to a job description: ATS match score, role-aware
tailoring, ATS-friendly output, and a guard that refuses anything you did not
write. A standalone module now, built to plug into Outreach later.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[api,pdf,dev]'
brew install pango           # for PDF output (WeasyPrint)

# score a resume against a job
.venv/bin/python -m resume_tailor score  examples/resume.example.json examples/job.frontend.json

# tailor it -> out/tailored.html (print to PDF), .txt, .json, report.json
.venv/bin/python -m resume_tailor tailor examples/resume.example.json examples/job.frontend.json -o out/fe

# a job pasted as plain text
.venv/bin/python -m resume_tailor tailor my/resume.json jd.txt --title "Frontend Developer"

# web UI + HTTP API -> open http://localhost:8090
.venv/bin/uvicorn resume_tailor.api:app --port 8090

.venv/bin/python -m pytest -q
```

**Easiest:** open the UI, click **Upload PDF…**, review the tags once, and save it as
`my/resume.json` (gitignored). Or write that file by hand from `examples/resume.example.json`.

## PDF in, PDF out

- **In: `POST /parse`** (raw PDF body). pdfplumber reads the text; qwen3:8b (`RT_PARSE_MODEL`)
  splits it into the resume shape; code then checks every bullet, skill and project tech item
  against the PDF and drops whatever doesn't match (reported, never silently fixed). Scanned
  PDFs (no text layer) are refused with a clear message. About 50 s a resume on an M2, once.
- **Review (once):** bullet tags decide which skills the model may mention, so the UI shows each
  bullet with the skills its text names, plus suggestions from the same job/project, to confirm.
- **Out: `POST /render/pdf`** or `options.pdf` on `/tailor`: a text-based PDF **rebuilt in the
  uploaded resume's own layout** (`style.py` reads page size, margins, fonts and sizes, name/headline/
  contact block, heading case/weight/rule, section order and names, bullet glyph, inline vs flush-right
  dates, how role lines read). Bundled Latin Modern (`resume_tailor/fonts/`, GUST Font License) covers
  LaTeX resumes; other fonts fall back to the closest system serif/sans. If tailoring makes it run past
  the original page count, type shrinks a little (to 91% at most) to fit. Rebuilt, not pixel-identical.
- **Nothing lost silently:** after the model, code puts misplaced fields back (dates glued to titles,
  the employer line in the wrong field, subtitles inside project names), takes detail lines verbatim from
  the PDF, and lists any PDF line not captured on the Check step.

## The UI flow

`http://localhost:8090` → **1 Upload** (PDF, saved resume or example) → **2 Check** (what was read,
layout captured, confirm skill tags per bullet) → **3 Job** (paste or pick a collected job; model
rewrite on/off) → **4 Review** (score, keywords, every bullet change, untick any you don't want) →
**5 Download** (PDF preview in your layout, download).

## Writing your resume for it

Tailoring only **chooses and orders** what you wrote. It never writes. So:

- **Bullets:** `text` is the neutral version. Add `variants` that frame the
  *same fact* for different roles: a frontend framing that names React and
  performance, a backend one that names the API and the cache. Same numbers, no
  new claims.
- **Tags:** list the skills a bullet really demonstrates. They aren't printed.
  They're used for ranking, and a wanted skill you tagged but never listed gets
  added to Skills.
- **Headlines / summaries:** write one for each role family (`frontend`,
  `backend`, `fullstack`, `mobile`, `data`, `devops`) and set `roles`.
- Keep 4–8 projects. The most relevant 3 are kept per job (`--max-projects`).

## How it works

| File | Does |
|---|---|
| `schema.py` | Resume / Job shapes. `Job` mirrors Outreach's `NaukriJob` (title, company, description, tags). |
| `skills.py` + `data/skills.json` | Finds canonical skills in text (aliases, safe word boundaries). Extend the JSON to teach it new skills. |
| `jd.py` | Job → weighted skills (title 3, tags 1.5, required 1, nice-to-have 0.5) and a role family. |
| `ats.py` | Score = 85% weighted keyword coverage + 15% title alignment, on **printed text only**. Format warnings alongside. |
| `tailor.py` | Tier 0: picks headline, summary, bullet variants; orders bullets, projects, skills. |
| `guard.py` | No-fabrication check. Has an `allow_rephrase` mode for model-written text. |
| `render.py` | Single-column ATS-friendly HTML (A4 print CSS) and plain text. |
| `rewrite.py` | Tier 1: the fine-tuned model rewords Tier 0's bullets (Ollama). Each bullet must pass `validate()`; a failing one keeps your wording; the resume must pass the guard. Model down → Tier 0 result. The summary is handled separately by `qwen3:8b` (`RT_SUMMARY_MODEL`), which may only *insert* skills from your job experience into a technology list already in it ("React/Next.js, Redux + Django"); every word you wrote stays. Concept skills the model pastes in Title Case ("Web Performance") are lowercased. |
| `style.py` | Reads a PDF's look into a `Style` (fonts, sizes, margins, headings, order, bullets, dates). |
| `parse.py` | PDF → Resume: text extraction, model structuring, word-for-word verification, tag suggestions. |
| `embed.py` | Optional local embeddings (`pip install '.[embed]'`, then `--embed`) for semantic ranking. |

## Roadmap

1. **Tier 0: done.** Structured resume, skill extraction, ATS score,
   variant-based tailoring, guard, HTML/text output, CLI + API.
2. **Data pipeline: built** (see below). 1,688 job descriptions collected, local
   teacher (Ollama qwen3:8b) working. Next: overnight run of about 300 seeds and about 1,200 rewrites.
3. **Fine-tune: notebook ready.** [`notebooks/finetune_kaggle.ipynb`](notebooks/finetune_kaggle.ipynb):
   Qwen3-4B + LoRA (Unsloth, 4-bit) on a free Kaggle T4. It scores the model before
   and after with the pipeline's own rules, then exports GGUF plus an Ollama Modelfile.
   Same notebook for Google Colab (free T4, no queue, data and results in Google Drive):
   [`notebooks/finetune_colab.ipynb`](notebooks/finetune_colab.ipynb). Both are generated by
   `notebooks/make_notebooks.py`; edit that, not the `.ipynb` files.
   ```bash
   p export && p bundle        # -> datasets/kaggle_upload.zip, upload as a PRIVATE Kaggle dataset
   # ...train on Kaggle, download resume-tailor-gguf.zip...
   ollama create resume-tailor -f Modelfile
   p eval --model resume-tailor --limit 60          # your model
   p eval --model qwen3:8b --think-off --limit 60   # the teacher, for comparison
   ```
4. **Model in the app: done.** `POST /tailor` with `options.rewrite: true` (UI: "Model rewrite"
   toggle, on when `GET /api/model` finds it). Model and Ollama URL: `RT_MODEL` (default
   `resume-tailor`), `RT_OLLAMA_URL`. About 2–3 s per entry on an M2. On a resume without
   hand-written variants it surfaces skills in context ("built the onboarding flow *using React*");
   the ATS score doesn't move because Tier 0 already lists tagged skills.
5. **Serve.** GGUF Q4 on the Oracle ARM VM via llama.cpp/Ollama, behind a
   queue (bulk apply doesn't need instant answers). Guard runs on every output.
6. **Outreach.** Call `POST /tailor` per approved job. Store the resume as
   JSON in Outreach (it holds only the uploaded file today). Shared auth via
   `User.apps`, plus a service token on this API.
7. **PDF in/out: done.** Next: OCR for scanned resumes.

## Dataset pipeline (`resume_tailor/pipeline/`)

The model being trained learns one narrow task. Given a job title, the job's
wanted skills and one entry's bullets (each with the skills it is allowed to
name), it rewrites those bullets to surface the relevant skills without
inventing anything. The prompt lives in `pipeline/prompt.py`, shared by data
generation, training and inference. If you change it, regenerate the data.

```bash
p() { .venv/bin/python -m resume_tailor.pipeline "$@"; }   # works in zsh and bash; files go to datasets/

p collect --linkedin ../../linkdin-post/data/leads.json \
           --naukri <backup>/naukrijobs.jsonl --ats <backup>/jobpostings.jsonl --fetch
p seed --resume my/resume.json            # your real entries
p seed --synthetic 300                    # fictional engineers, via the teacher
p pair --per-seed 4                       # each entry x 4 jobs (75% same role)
p generate --rpm 25                       # resumable; Ctrl-C and rerun any time
p filter                                  # automatic checks -> clean.jsonl / rejected.jsonl
p review --n 30                           # read a sample yourself, drop bad ones
p export                                  # export/train|val|test.jsonl, chat format
p stats
```

**Teacher model.** Set up locally: Ollama runs as a Homebrew service with
`qwen3:8b` (Apache-2.0, about 5 GB, runs on the M2's GPU).

```bash
export TEACHER_BASE_URL=http://localhost:11434 TEACHER_MODEL=qwen3:8b
```

Port 11434 automatically uses Ollama's native API with thinking turned off and
JSON output forced: about 7–15 s a call, versus about 80 s through its
OpenAI-compatible endpoint. Hosted alternative: any OpenAI-compatible URL plus
`TEACHER_API_KEY` (and `TEACHER_NO_THINK=1` for reasoning models).
`TEACHER_MODEL=stub` runs everything offline for testing (not training data).

**Repair.** When a reply fails `validate()`, `generate` sends it back once with
the exact reasons (`--repairs 1`). Only the final reply is kept. On qwen3:8b
this took the pass rate from about 38% to about 62%.

Ollama service: `brew services stop ollama` / `start ollama`. It unloads the
model after 5 idle minutes, so it doesn't hold memory while unused.

Choose a model whose **licence allows training on its outputs**. Apache-2.0
open-weight models are the safe choice. Don't use Gemini, OpenAI or Claude
outputs: their terms restrict training other models on them. Running a model
locally with Ollama on the Mac has no rate limits; free hosted tiers are faster
but rate-limited (use `--rpm`).

The teacher is sent only job titles, skill lists and bullets: never the raw
job posts, never anyone's contact details.

**What `filter` rejects** (`pipeline/validate.py`): bad JSON, wrong bullet
count, naming a skill outside the bullet's allowed list, any changed, added or
dropped number, more than 220 chars, first person, surfacing fewer wanted skills
than before, returning the input unchanged when it could have improved it, or
introducing a capitalised name or acronym that is in neither the original nor
the skill list (e.g. "AWS **IAM**" from "access controls"). On top of that
(`pipeline/quality.py`, data only): posts whose title names no role (people's
project showcases, hooks, skill lists) are dropped and the rest get a clean
title ("We're Hiring | UI Developer" → "UI Developer"), and seeds that make a
backwards claim ("*increased* load time by 30%") are dropped.
Expect to lose 10–30% of real teacher output. That's the point.

**Split.** Train, val and test are split by *seed*, so no entry seen in
training shows up in evaluation.

## Outreach contract

```
POST /tailor
{ "resume": <Resume>, "job": {"title","company","description","tags"},
  "options": {"max_projects": 3, "html": true} }
→ { "resume", "role", "before": ScoreReport, "after": ScoreReport, "changes": [..], "html"? }
422 { "detail": { "guard": [violations] } }   // never from Tier 0
```
