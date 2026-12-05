"""
Stage 2 -- seed experience entries into datasets/seeds.jsonl.

A seed is one job/project entry: a title and its bullets, each with the
skills it really used (tags). Two sources:
  - your own resume(s): real, but only a handful of entries
  - synthetic personas from the teacher: fictional engineers across roles,
    seniorities and domains, for volume and variety. No real person.

Synthetic bullets are written outcome-first and name no technology, with the
technologies in tags. That is deliberate: it is exactly the gap the model is
learning to close (surface the relevant tagged skills for a given job).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterator
from pathlib import Path

from ..schema import Bullet, Resume
from ..skills import default
from .teacher import Teacher

ROLES = ["frontend", "backend", "fullstack", "mobile", "data", "devops"]
SENIORITY = ["Junior", "Mid-level", "Senior"]
DOMAINS = ["fintech", "e-commerce", "healthtech", "edtech", "logistics", "B2B SaaS",
           "media streaming", "travel", "gaming", "HR tech", "food delivery", "insurance"]
# Coherent stacks, the way real teams use them. A persona takes most of one
# stack, so its bullets read like one engineer's work rather than a skill lottery.
STACKS = {
    "frontend": [
        ["React", "TypeScript", "Next.js", "Redux", "Jest", "React Testing Library", "Tailwind CSS", "Web Performance", "Accessibility"],
        ["React", "JavaScript", "Redux", "Webpack", "Sass", "Storybook", "Design Systems", "Cypress", "Responsive Design"],
        ["Angular", "TypeScript", "Sass", "Unit Testing", "REST APIs", "Responsive Design", "Accessibility"],
        ["Vue", "JavaScript", "Vite", "Tailwind CSS", "PWA", "Playwright", "Figma"],
    ],
    "backend": [
        ["Node.js", "Express", "MongoDB", "Redis", "REST APIs", "Docker", "AWS", "Jest"],
        ["Java", "Spring Boot", "PostgreSQL", "Kafka", "Microservices", "Docker", "Kubernetes", "Unit Testing"],
        ["Python", "Django", "PostgreSQL", "Redis", "REST APIs", "Docker", "AWS", "CI/CD"],
        ["Go", "PostgreSQL", "Microservices", "Kafka", "Kubernetes", "GCP", "Terraform"],
        ["Python", "FastAPI", "PostgreSQL", "RabbitMQ", "Docker", "CI/CD", "Linux"],
    ],
    "fullstack": [
        ["React", "Node.js", "Express", "MongoDB", "TypeScript", "REST APIs", "AWS", "Jest"],
        ["Next.js", "TypeScript", "Prisma", "PostgreSQL", "Tailwind CSS", "Vercel", "SSR"],
        ["React", "Python", "Django", "PostgreSQL", "Redux", "Docker", "CI/CD"],
        ["Angular", "Java", "Spring Boot", "MySQL", "REST APIs", "Docker"],
    ],
    "mobile": [
        ["React Native", "TypeScript", "Redux", "Firebase", "REST APIs", "Jest"],
        ["Flutter", "Firebase", "REST APIs", "CI/CD", "Unit Testing"],
        ["Android", "Kotlin", "REST APIs", "Unit Testing", "CI/CD"],
        ["iOS", "Swift", "REST APIs", "Unit Testing", "Git"],
    ],
    "data": [
        ["Python", "Pandas", "NumPy", "SQL", "Machine Learning", "AWS"],
        ["Python", "PyTorch", "Machine Learning", "LLMs", "FastAPI", "Docker"],
        ["Python", "SQL", "PostgreSQL", "Kafka", "AWS", "Linux"],
    ],
    "devops": [
        ["AWS", "Terraform", "Kubernetes", "Docker", "CI/CD", "Linux", "Nginx"],
        ["GCP", "Kubernetes", "Docker", "CI/CD", "Linux", "Python"],
        ["Azure", "Docker", "CI/CD", "Terraform", "Linux"],
    ],
}
FOCUS = ["shipping a customer-facing feature", "performance", "reliability and incidents",
         "testing and quality", "developer tooling", "a migration or refactor",
         "cost reduction", "security", "data and reporting", "mentoring and collaboration",
         "accessibility and UX", "scaling for growth"]

SEED_SYSTEM = """You invent realistic, fictional resume entries for software engineers.

Given a persona, write ONE job entry: a job title and 3-5 bullets.
- Each bullet: one sentence, past-tense verb first, a concrete outcome with a plausible number, under 180 characters.
- Do NOT name any technology, language, framework or tool in the text. Describe the work and its outcome in plain words ("the checkout page", "the payments API", "the release pipeline").
- Put the 1-3 technologies the work really used in that bullet's "tags", chosen only from the persona's stack.
- Cover the persona's "focus" areas. Vary the numbers and the kind of outcome (%, time, users, money, counts); don't reuse the same figure.
- No company names, no people's names.

Reply with JSON only: {"title": "...", "bullets": [{"text": "...", "tags": ["..."]}]}"""


def _id(*parts: str) -> str:
    return "seed_" + hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


def _canonical_tags(tags: list[str]) -> list[str]:
    tax = default()
    out: list[str] = []
    for t in tags:
        c = tax.canonical(t)
        if c and c not in out:
            out.append(c)
    return out


def from_resume(path: Path) -> Iterator[dict]:
    r = Resume.model_validate_json(Path(path).read_text())
    entries = [(e.title, e.bullets) for e in r.experience] + [(p.name, p.bullets) for p in r.projects]
    for title, bullets in entries:
        if not bullets:
            continue
        yield {"id": _id(str(path), title, bullets[0].text), "source": "resume", "title": title,
               "bullets": [{"text": b.text, "tags": _canonical_tags(b.tags)} for b in bullets]}


def persona(rng: random.Random) -> dict:
    role = rng.choice(ROLES)
    base = rng.choice(STACKS[role])
    stack = rng.sample(base, k=max(4, len(base) - rng.randint(0, 2)))
    return {"role": role, "seniority": rng.choice(SENIORITY), "domain": rng.choice(DOMAINS),
            "stack": stack, "focus": rng.sample(FOCUS, 3)}


def synthetic(teacher: Teacher, n: int, seed: int = 7, log=print) -> Iterator[dict]:
    rng = random.Random(seed)
    made = 0
    attempts = 0
    while made < n and attempts < n * 3:
        attempts += 1
        p = persona(rng)
        reply = teacher.complete(SEED_SYSTEM, json.dumps({"persona": p}), temperature=0.9)
        entry = _parse_seed(reply, p)
        if entry is None:
            log(f"  skipped an unparseable seed ({attempts})")
            continue
        made += 1
        if made % 10 == 0:
            log(f"  {made}/{n} seeds")
        yield entry


def _parse_seed(reply: str, p: dict) -> dict | None:
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0:
        return None
    try:
        data = json.loads(reply[start:end + 1])
    except json.JSONDecodeError:
        return None
    tax = default()
    bullets = []
    for b in data.get("bullets", []):
        if not isinstance(b, dict) or not isinstance(b.get("text"), str):
            continue
        # Tags must come from the persona's stack: anything else is the
        # teacher improvising, and would teach the student to do the same.
        tags = [t for t in _canonical_tags(b.get("tags", [])) if t in p["stack"]]
        named = set(tax.find(b["text"]))
        # Text naming a tech it didn't tag is the teacher improvising; text
        # naming all its tags leaves nothing to surface. Both teach nothing.
        if named - set(tags) or (tags and set(tags) <= named):
            continue
        bullets.append({"text": b["text"].strip(), "tags": tags})
    if len(bullets) < 2 or not isinstance(data.get("title"), str):
        return None
    return {"id": _id(json.dumps(p, sort_keys=True), bullets[0]["text"]), "source": "synthetic",
            "title": data["title"].strip(), "persona": p, "bullets": bullets}


def as_bullets(seed: dict) -> list[Bullet]:
    return [Bullet(text=b["text"], tags=b["tags"]) for b in seed["bullets"]]
