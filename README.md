# resume-tailor

Tailors a structured resume to a job description: ATS match score, role-aware
tailoring, ATS-friendly output, and a guard that refuses anything you did not
write. A standalone module now, built to plug into Outreach later.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[api,dev]'

# score a resume against a job
.venv/bin/python -m resume_tailor score  examples/resume.example.json examples/job.frontend.json

# tailor it -> out/tailored.html (print to PDF), .txt, .json, report.json
.venv/bin/python -m resume_tailor tailor examples/resume.example.json examples/job.frontend.json -o out/fe

# a job pasted as plain text
.venv/bin/python -m resume_tailor tailor my/resume.json jd.txt --title "Frontend Developer"

# HTTP API
.venv/bin/uvicorn resume_tailor.api:app --port 8090

.venv/bin/python -m pytest -q
```

Put your real resume in `my/resume.json` (gitignored), copying the shape of
`examples/resume.example.json`.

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
| `embed.py` | Optional local embeddings (`pip install '.[embed]'`, then `--embed`) for semantic ranking. |

## Roadmap

1. **Tier 0: done.** Structured resume, skill extraction, ATS score,
   variant-based tailoring, guard, HTML/text output, CLI + API.
2. **Data pipeline.** Job descriptions from Outreach/jobleads → generate
   tailored rewrites with a large *open-licence* model → filter with
   `guard.check(..., allow_rephrase=True)` → spot-check by hand. Target: 500–2,000 pairs.
3. **Fine-tune.** 3–4B instruct model, LoRA via Unsloth on free Kaggle/Colab
   GPU. Output = JSON edits (rephrased bullets) on top of Tier 0's output, not a
   whole resume.
4. **Serve.** GGUF Q4 on the Oracle ARM VM via llama.cpp/Ollama, behind a
   queue (bulk apply doesn't need instant answers). Guard runs on every output.
5. **Outreach.** Call `POST /tailor` per approved job. Store the resume as
   JSON in Outreach (it holds only the uploaded file today). Shared auth via
   `User.apps`, plus a service token on this API.
6. **PDF.** Server-side PDF rendering for email attachments.

## Outreach contract

```
POST /tailor
{ "resume": <Resume>, "job": {"title","company","description","tags"},
  "options": {"max_projects": 3, "html": true} }
→ { "resume", "role", "before": ScoreReport, "after": ScoreReport, "changes": [..], "html"? }
422 { "detail": { "guard": [violations] } }   // never from Tier 0
```
# resume_tailor
# resume_tailor
