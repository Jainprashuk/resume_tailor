"""
The teacher: a large model that writes the training examples.

Any OpenAI-compatible chat endpoint works -- Groq, OpenRouter, Together, or
Ollama / llama.cpp running locally. Configure with env vars:

  TEACHER_BASE_URL   e.g. https://api.groq.com/openai/v1  or  http://localhost:11434
  TEACHER_API_KEY    (not needed for local Ollama)
  TEACHER_MODEL      the model id on that endpoint, e.g. qwen3:8b
  TEACHER_NO_THINK=1 hosted reasoning models: ask them to skip hidden "thinking"
  TEACHER_KIND=ollama  use Ollama's native API (automatic for port 11434)

LICENCE: pick a model whose licence allows training another model on its
outputs (many Apache-2.0 open-weight models do). Several commercial APIs
forbid it in their terms -- check before generating.

`StubTeacher` (TEACHER_MODEL=stub) needs no network; it exists so the
pipeline can be run and tested end to end offline. Its data is not for training.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Protocol


class Teacher(Protocol):
    name: str

    def complete(self, system: str, user: str, temperature: float | None = None) -> str: ...


class TeacherError(RuntimeError):
    pass


_THINK = re.compile(r"<think>.*?</think>", re.S)


def _post_json(url: str, body: dict, headers: dict, timeout: float, retries: int) -> dict:
    """POST with retries on 429/5xx/network errors, honouring Retry-After."""
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json", **headers}
    delay = 2.0
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if not (e.code == 429 or e.code >= 500) or attempt == retries:
                raise TeacherError(f"HTTP {e.code}: {e.read()[:300]!r}") from e
            wait = float(e.headers.get("retry-after") or delay)
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == retries:
                raise TeacherError(str(e)) from e
            wait = delay
        time.sleep(wait)
        delay = min(delay * 2, 60)
    raise TeacherError("unreachable")


class OpenAICompatTeacher:
    def __init__(self, base_url: str, model: str, api_key: str = "",
                 temperature: float = 0.4, timeout: float = 180.0, retries: int = 4,
                 no_think: bool = False):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.name = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.temperature = temperature
        self.timeout = timeout
        self.retries = retries
        self.no_think = no_think

    def complete(self, system: str, user: str, temperature: float | None = None) -> str:
        if self.no_think:
            user += "\n/no_think"
        data = _post_json(self.url, {
            "model": self.name,
            "temperature": self.temperature if temperature is None else temperature,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }, self.headers, self.timeout, self.retries)
        return _THINK.sub("", data["choices"][0]["message"]["content"] or "").strip()


class OllamaTeacher:
    """Ollama's native API. Preferred locally: `think: false` really turns off
    Qwen3-style reasoning (the OpenAI-compatible endpoint ignores /no_think and
    spends ~10x the time), and `format: json` guarantees parseable output."""

    def __init__(self, base_url: str, model: str, temperature: float = 0.4,
                 timeout: float = 300.0, retries: int = 2, think: bool | None = False):
        self.url = re.sub(r"/v1/?$", "", base_url.rstrip("/")) + "/api/chat"
        self.name = model
        self.temperature = temperature
        self.timeout = timeout
        self.retries = retries
        self.think = think  # None: leave unset, for models without a thinking mode

    def complete(self, system: str, user: str, temperature: float | None = None) -> str:
        data = _post_json(self.url, {
            "model": self.name,
            "stream": False,
            **({} if self.think is None else {"think": self.think}),
            "format": "json",
            "options": {"temperature": self.temperature if temperature is None else temperature},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }, {}, self.timeout, self.retries)
        return _THINK.sub("", data["message"]["content"] or "").strip()


class StubTeacher:
    """Deterministic offline teacher for pipeline tests."""

    name = "stub"

    def complete(self, system: str, user: str, temperature: float | None = None) -> str:
        data, _ = json.JSONDecoder().raw_decode(user)  # repair prompts append feedback
        if "persona" in data:
            p = data["persona"]
            stack = p["stack"][:3]
            a, b = p["stack"][0], p["stack"][1]
            return json.dumps({
                "title": f"{p['seniority']} {p['role'].title()} Engineer",
                "bullets": [
                    {"full": f"Rebuilt the checkout flow with {a}, lifting conversion by 12%.",
                     "plain": "Rebuilt the checkout flow, lifting conversion by 12%."},
                    {"full": f"Cut page load time from 3.1s to 1.4s across 40 screens using {b}.",
                     "plain": "Cut page load time from 3.1s to 1.4s across 40 screens."},
                    {"full": "Mentored 2 junior developers through their first releases.",
                     "plain": "Mentored 2 junior developers through their first releases."},
                ],
            })
        wanted = data["wanted"]
        out = []
        for b in data["bullets"]:
            add = [s for s in wanted if s in b["may_mention"] and s.lower() not in b["text"].lower()][:2]
            text = b["text"].rstrip(".")
            out.append(f"{text} using {' and '.join(add)}." if add else b["text"])
        return json.dumps({"bullets": out})


def from_env() -> Teacher:
    model = os.environ.get("TEACHER_MODEL", "")
    if model == "stub":
        return StubTeacher()
    base = os.environ.get("TEACHER_BASE_URL", "")
    if not (base and model):
        raise TeacherError("Set TEACHER_BASE_URL and TEACHER_MODEL (or TEACHER_MODEL=stub to dry-run).")
    if os.environ.get("TEACHER_KIND") == "ollama" or ":11434" in base:
        return OllamaTeacher(base, model)
    return OpenAICompatTeacher(base, model, os.environ.get("TEACHER_API_KEY", ""),
                               no_think=os.environ.get("TEACHER_NO_THINK") == "1")
