"""
Skill taxonomy: finds canonical skills in free text.

Matching is alias-based on word boundaries, with '+', '#' and '.' treated as
word characters where it matters, so "MySQL" never yields SQL, "JavaScript"
never yields Java, and "C++" is found intact. Aliases prefixed '=' match only
their exact case, which keeps English words ("go ahead", "next steps") out.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).parent / "data" / "skills.json"

# A skill may not be preceded or followed by another word character. '.' is
# allowed on the right so a sentence-final "React." still counts.
_LEFT = r"(?<![A-Za-z0-9_+#.])"
_RIGHT = r"(?![A-Za-z0-9_+#])"


@dataclass(frozen=True)
class Skill:
    name: str
    category: str
    aliases: tuple[str, ...]


class Taxonomy:
    def __init__(self, skills: list[Skill]):
        self.skills = {s.name: s for s in skills}
        self._lookup: dict[str, str] = {}
        patterns: list[tuple[re.Pattern[str], str]] = []
        for s in skills:
            self._lookup[s.name.lower()] = s.name
            terms: dict[str, bool] = {}
            for a in s.aliases:
                exact = a.startswith("=")
                terms[a[1:] if exact else a.lower()] = exact
            # The canonical name is itself an alias, case-insensitively --
            # unless it is listed exact-case ("=Go"), as English words are.
            if s.name not in terms:
                terms.setdefault(s.name.lower(), False)
            for term, exact in terms.items():
                if not exact:
                    self._lookup[term.lower()] = s.name
                flags = 0 if exact else re.IGNORECASE
                patterns.append((re.compile(_LEFT + re.escape(term) + _RIGHT, flags), s.name))
        self._patterns = patterns

    def spans(self, text: str) -> list[tuple[int, int, str]]:
        """(start, end, canonical skill) for each mention in `text`."""
        if not text:
            return []
        spans: list[tuple[int, int, str]] = []
        for pat, name in self._patterns:
            spans += [(m.start(), m.end(), name) for m in pat.finditer(text)]
        # A match inside a longer match of another skill is part of that name,
        # not a mention: "React Native" is not React, "Tailwind CSS" not CSS,
        # and "React.js" is one mention of React, not two.
        kept: list[tuple[int, int, str]] = []
        for s, e, name in spans:
            if any(s2 <= s and e <= e2 and (e2 - s2) > (e - s)
                   for s2, e2, _ in spans):
                continue
            if (s, e, name) in kept:  # two aliases of one skill on the same text
                continue
            kept.append((s, e, name))
        return sorted(kept)

    def find(self, text: str) -> dict[str, int]:
        """Canonical skill -> number of mentions in `text`."""
        counts: dict[str, int] = {}
        for _, _, name in self.spans(text):
            counts[name] = counts.get(name, 0) + 1
        return counts

    def canonical(self, term: str) -> str | None:
        """Map a free-form skill label ("reactjs", "React") to its canonical name."""
        t = term.strip().lower()
        if t in self._lookup:
            return self._lookup[t]
        found = self.find(term)
        return next(iter(found)) if len(found) == 1 else None

    def category(self, name: str) -> str:
        s = self.skills.get(name)
        return s.category if s else "general"


def load(path: Path | str = DATA) -> Taxonomy:
    raw = json.loads(Path(path).read_text())
    return Taxonomy([
        Skill(name, v["category"], tuple(v.get("aliases", [])))
        for name, v in raw["skills"].items()
    ])


@lru_cache(maxsize=1)
def default() -> Taxonomy:
    return load()
