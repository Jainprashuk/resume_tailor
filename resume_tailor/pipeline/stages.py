"""
Stages 3-6: pair seeds with jobs, generate rewrites, filter, review, export.

  pairs.jsonl   seed x JD tasks (mostly same role, some cross-role)
  raw.jsonl     teacher replies, appended; generation resumes where it left off
  clean.jsonl   replies that passed validate(); rejected.jsonl with reasons
  review.jsonl  your keep/drop decisions on a sample
  train/val/test.jsonl  chat-format examples, split by seed so no entry
                leaks from training into evaluation
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

from ..jd import JobProfile, detect_role
from ..skills import default
from .prompt import (SYSTEM, TEACHER_SYSTEM, assistant_message, build_task, parse_reply,
                     teacher_message, user_message)
from .seeds import as_bullets
from .teacher import Teacher, TeacherError
from .quality import backwards_claim, clean_title
from .validate import revert_cosmetic, validate


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


# ── pair ─────────────────────────────────────────────────────────────────────

def seed_role(seed: dict) -> str:
    if "persona" in seed:
        return seed["persona"]["role"]
    tags = {t: 1.0 for b in seed["bullets"] for t in b["tags"]}
    return detect_role(seed["title"], tags, default())


def pair(seeds: list[dict], jds: list[dict], per_seed: int = 4, same_role: float = 0.75,
         seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    by_role: dict[str, list[dict]] = {}
    for j in jds:
        by_role.setdefault(j["role"], []).append(j)
    out = []
    for s in seeds:
        role = seed_role(s)
        same = by_role.get(role, [])
        n_same = min(len(same), round(per_seed * same_role))
        picked = rng.sample(same, n_same) if n_same else []
        others = [j for j in jds if j not in picked]
        picked += rng.sample(others, min(len(others), per_seed - len(picked)))
        for j in picked:
            out.append({"id": f"{s['id']}:{j['id']}", "seed_id": s["id"], "jd_id": j["id"]})
    return out


def make_task(seed: dict, jd: dict) -> dict:
    profile = JobProfile(role=jd["role"], skills=jd["skills"])
    task = build_task(jd["title"], profile, as_bullets(seed), default())
    for tb, sb in zip(task["bullets"], seed["bullets"]):
        if sb.get("full"):
            tb["reference"] = sb["full"]
    return task


# ── generate ─────────────────────────────────────────────────────────────────

def repair_message(task: dict, reply: str, reasons: list[str]) -> str:
    """Ask the teacher to fix exactly what validate() rejected. Only the final
    reply is stored, so training data never shows the broken attempt."""
    problems = "\n".join(f"- {r}" for r in reasons)
    return (f"{teacher_message(task)}\n\nYour previous answer:\n{reply.strip()}\n\n"
            f"It broke these rules (bullets are numbered from 1):\n{problems}\n\n"
            "Fix only those problems. Keep every number from the input bullet. "
            "Reply with JSON only.")


def generate(pairs: list[dict], seeds: dict[str, dict], jds: dict[str, dict], teacher: Teacher,
             raw_path: Path, limit: int | None = None, rpm: float = 0, repairs: int = 1,
             log=print) -> Counter:
    tax = default()
    done = {r["id"] for r in read_jsonl(raw_path)}
    todo = [p for p in pairs if p["id"] not in done]
    if limit is not None:
        todo = todo[:limit]
    log(f"generate: {len(done)} already done, {len(todo)} to go with {teacher.name}")
    gap = 60.0 / rpm if rpm else 0.0
    stats: Counter = Counter()
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with open(raw_path, "a") as f:
        for i, p in enumerate(todo, 1):
            t0 = time.monotonic()
            task = make_task(seeds[p["seed_id"]], jds[p["jd_id"]])
            try:
                reply = teacher.complete(TEACHER_SYSTEM, teacher_message(task))
                attempts = 1
                for _ in range(repairs):
                    reasons = validate(task, revert_cosmetic(task, parse_reply(reply), tax), tax)
                    if not reasons:
                        break
                    reply = teacher.complete(TEACHER_SYSTEM, repair_message(task, reply, reasons))
                    attempts += 1
            except TeacherError as e:
                log(f"  stopped at {i}: {e}")
                stats["error"] += 1
                break
            stats[f"attempts_{attempts}"] += 1
            f.write(json.dumps({"id": p["id"], "seed_id": p["seed_id"], "jd_id": p["jd_id"],
                                "teacher": teacher.name, "attempts": attempts,
                                "task": task, "reply": reply},
                               ensure_ascii=False) + "\n")
            f.flush()
            stats["generated"] += 1
            if i % 25 == 0:
                log(f"  {i}/{len(todo)}")
            if gap:
                time.sleep(max(0.0, gap - (time.monotonic() - t0)))
    return stats


# ── filter ───────────────────────────────────────────────────────────────────

def filter_raw(raw_path: Path, clean_path: Path, rejected_path: Path) -> Counter:
    tax = default()
    clean, rejected = [], []
    stats: Counter = Counter()
    for r in read_jsonl(raw_path):
        out = revert_cosmetic(r["task"], parse_reply(r["reply"]), tax)
        reasons = validate(r["task"], out, tax)
        # Data-only checks (inference never sees these inputs fail):
        title = clean_title(r["task"]["job_title"], tax)
        if title is None:
            reasons.append("job title names no role (post is not a job ad)")
        else:
            r["task"] = {**r["task"], "job_title": title}
        if any(backwards_claim(b["text"]) for b in r["task"]["bullets"]):
            reasons.append("original bullet makes a backwards claim (e.g. 'increased load time')")
        if reasons:
            rejected.append({**r, "reasons": reasons})
            for reason in reasons:
                stats["reject: " + reason.split(":")[0].lstrip("#0123456789 ")] += 1
        else:
            clean.append({"id": r["id"], "seed_id": r["seed_id"], "jd_id": r["jd_id"],
                          "teacher": r["teacher"], "task": r["task"], "output": out})
    stats["clean"] = write_jsonl(clean_path, clean)
    stats["rejected"] = write_jsonl(rejected_path, rejected)
    return stats


# ── review ───────────────────────────────────────────────────────────────────

def review(clean_path: Path, review_path: Path, n: int = 20, seed: int | None = None) -> Counter:
    decided = {r["id"] for r in read_jsonl(review_path)}
    pool = [r for r in read_jsonl(clean_path) if r["id"] not in decided]
    random.Random(seed).shuffle(pool)
    stats: Counter = Counter()
    with open(review_path, "a") as f:
        for r in pool[:n]:
            t = r["task"]
            print("\n" + "=" * 78)
            print(f"JOB: {t['job_title'][:90]}\nWANTED: {', '.join(t['wanted'])}")
            for b, new in zip(t["bullets"], r["output"]):
                print(f"\n  before: {b['text']}\n  after:  {new}\n  may mention: {', '.join(b['may_mention'])}")
            ans = input("\nkeep? [y]es / [n]o / [q]uit > ").strip().lower()
            if ans == "q":
                break
            keep = ans != "n"
            note = "" if keep else input("why (optional) > ").strip()
            f.write(json.dumps({"id": r["id"], "keep": keep, "note": note}) + "\n")
            stats["kept" if keep else "dropped"] += 1
    return stats


# ── export ───────────────────────────────────────────────────────────────────

def _split(seed_id: str, val: float, test: float) -> str:
    x = int(hashlib.sha1(seed_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if x < test else "val" if x < test + val else "train"


def _unchanged(r: dict) -> bool:
    return r["output"] == [b["text"] for b in r["task"]["bullets"]]


def export(clean_path: Path, review_path: Path, out_dir: Path,
           val: float = 0.05, test: float = 0.05, max_unchanged: float = 0.15) -> Counter:
    """Chat-format splits. Examples where nothing changed teach restraint, but
    in bulk they teach laziness: they are capped at `max_unchanged` of the rest."""
    dropped = {r["id"] for r in read_jsonl(review_path) if not r["keep"]}
    rows = [r for r in read_jsonl(clean_path) if r["id"] not in dropped]
    changed = [r for r in rows if not _unchanged(r)]
    same = [r for r in rows if _unchanged(r)]
    cap = int(len(changed) * max_unchanged / (1 - max_unchanged))
    random.Random(0).shuffle(same)
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for r in changed + same[:cap]:
        splits[_split(r["seed_id"], val, test)].append({
            "id": r["id"],
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_message(r["task"])},
                {"role": "assistant", "content": assistant_message(r["output"])},
            ],
        })
    stats: Counter = Counter()
    for name, rows in splits.items():
        stats[name] = write_jsonl(out_dir / f"{name}.jsonl", rows)
    stats["dropped_in_review"] = len(dropped)
    stats["unchanged_capped_out"] = max(0, len(same) - cap)
    return stats
