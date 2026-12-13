"""Fix typos before the rules parse a message: the model proposes, a guard decides.

The guard keeps the original text and swaps in a corrected word only where it is a small
edit of the same word ("hovewer" -> "however"). Added, removed or reworded words are ignored.
"""

from __future__ import annotations

import difflib
import re
from importlib.resources import files
from math import ceil

from horizons_nkg.llm import LLMClient, LLMError

PROMPT = files("horizons_nkg") / "prompts" / "spelling.txt"
WORD = re.compile(r"[^\W_][\w'-]*")


def _distance(a: str, b: str) -> int:
    """Edits between two words, counting a swap of neighbouring letters as one."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[len(a)][len(b)]


def _close(old: str, new: str) -> bool:
    """A typo fix: same first letter, at most one edit per three letters."""
    a, b = old.lower(), new.lower()
    return a[0] == b[0] and _distance(a, b) <= max(1, ceil(len(a) / 3))


def guard(original: str, corrected: str) -> str:
    """The original text with only the corrected words that are small edits of it."""
    old = list(WORD.finditer(original))
    new = WORD.findall(corrected)
    match = difflib.SequenceMatcher(
        a=[m[0].lower() for m in old], b=[w.lower() for w in new], autojunk=False
    )
    swaps = {}
    for tag, i1, i2, j1, j2 in match.get_opcodes():
        if tag == "replace" and i2 - i1 == j2 - j1:
            pairs = zip(range(i1, i2), new[j1:j2], strict=True)
            swaps |= {i: w for i, w in pairs if _close(old[i][0], w)}
    out, last = [], 0
    for i, m in enumerate(old):
        out += [original[last : m.start()], swaps.get(i, m[0])]
        last = m.end()
    return "".join(out) + original[last:]


class SpellingCorrector:
    """Asks the model for a corrected message and keeps what the guard accepts."""

    def __init__(self, client: LLMClient, *, max_tokens: int = 1024) -> None:
        self.client = client
        self.max_tokens = max_tokens
        self.prompt = PROMPT.read_text(encoding="utf-8")

    def __call__(self, text: str) -> str:
        messages = [{"role": "user", "content": self.prompt.format(text=text)}]
        options = {"temperature": 0, "reasoning_effort": "none", "max_tokens": self.max_tokens}
        try:
            reply = self.client.chat(messages, **options)
        except LLMError:
            return text
        return guard(text, reply.strip())
