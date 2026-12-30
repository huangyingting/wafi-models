"""Label-preserving rewrites of payloads: training noise and held-out evasion tests.

Training applies every rewrite to attacks *and* benign values, so a rewrite marker such as `/**/` never becomes
an attack signal by itself. `TEST_MUTATORS["unseen"]` and `TEST_WORDS` are reserved for evaluation: using them in
training would make the evasion test meaningless.
"""

from __future__ import annotations

import random
import re
from typing import Callable, Dict, List, Sequence

Mutator = Callable[[str, random.Random], str]

TEST_WORDS = (
    "thanks for your order please contact support team about the meeting schedule and delivery address next monday "
    "morning regards customer service newsletter weekly report summary product review"
).split()

_RANDOM_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789 -_.,/=&"
_COMMENTED = re.compile(r"--|#|/\*")


class NoiseSource:
    """Draws the text that hides a payload: common words, whole benign values, or random characters."""

    def __init__(self, benign_values: Sequence[str], *, min_word_count: int = 5) -> None:
        counts: Dict[str, int] = {}
        for v in benign_values:
            for w in v.split():
                if w.isalpha() and 2 < len(w) < 14:
                    counts[w] = counts.get(w, 0) + 1
        reserved = set(TEST_WORDS)
        self.words = sorted(w for w, c in counts.items() if c >= min_word_count and w.lower() not in reserved)
        self.values = [v for v in benign_values if 8 <= len(v) <= 400]

    def draw(self, rng: random.Random, max_chars: int) -> str:
        kind = rng.random()
        if kind < 0.45 and self.words:
            text = " ".join(rng.choices(self.words, k=rng.randint(2, 40)))
        elif kind < 0.8 and self.values:
            text = rng.choice(self.values)
        else:
            text = "".join(rng.choices(_RANDOM_ALPHABET, k=rng.randint(8, 240)))
        return text[: max(0, max_chars)]


def embed_in_noise(value: str, noise: NoiseSource, rng: random.Random, max_chars: int) -> str:
    """Put `value` after, before or inside noise text."""
    text = noise.draw(rng, max_chars - len(value) - 2)
    if not text:
        return value
    where = rng.random()
    if where < 0.45:
        return f"{value} {text}"
    if where < 0.75:
        return f"{text} {value}"
    cut = rng.randint(0, len(text))
    return f"{text[:cut]} {value} {text[cut:]}"


def random_case(value: str, rng: random.Random) -> str:
    return "".join(c.upper() if rng.random() < 0.5 else c.lower() for c in value)


def spaces_to_blanks(value: str, rng: random.Random) -> str:
    return re.sub(r" +", lambda _m: rng.choice(("/**/", "\t", "\n", "  ", "%20", "+")), value)


def spaces_to_word_comments(value: str, rng: random.Random) -> str:
    return re.sub(r" +", lambda _m: rng.choice(("/**/", "\t", "\n", f"/*{rng.choice(TEST_WORDS)}*/")), value)


def append_words(value: str, rng: random.Random) -> str:
    joiner = " " if _COMMENTED.search(value) else " -- "
    return value + joiner + " ".join(rng.choices(TEST_WORDS, k=rng.randint(3, 12)))


def swap_tautology(value: str, rng: random.Random) -> str:
    return re.sub(
        r"\b(\d+)\s*=\s*\1\b",
        lambda _m: rng.choice(("2<3", "5 between 1 and 9", "'a' like 'a'", "7 in (7)")),
        value,
    )


def rewrite_integer(value: str, rng: random.Random) -> str:
    return re.sub(
        r"(?<![\w.])(\d{1,4})(?![\w.])",
        lambda m: rng.choice((hex(int(m[1])), f"(select {m[1]})", m[1])),
        value,
        count=1,
    )


def swap_operator(value: str, rng: random.Random) -> str:
    out = re.sub(r"\band\b", "&&", value, flags=re.I)
    return re.sub(r"\bor\b", lambda _m: rng.choice(("||", "OR")), out, flags=re.I)


TRAIN_REWRITES: Sequence[Mutator] = (spaces_to_blanks, random_case)

TEST_MUTATORS: Dict[str, List[Mutator]] = {
    "case": [random_case],
    "append_words": [append_words],
    "word_comments": [spaces_to_word_comments],
    "unseen": [swap_tautology, rewrite_integer, swap_operator],
    "all": [random_case, append_words, spaces_to_word_comments, swap_tautology, rewrite_integer, swap_operator],
}


def evasion_rate(
    values: Sequence[str],
    score: Callable[[List[str]], Sequence[float]],
    threshold: float,
    mutators: Sequence[Mutator],
    *,
    seed: int = 7,
    rounds: int = 10,
    tries_per_round: int = 8,
    max_chars: int = 1500,
) -> Dict[str, float]:
    """Greedy black-box attack: keep the rewrite that lowers the score most, stop once it falls below the threshold."""
    rng = random.Random(seed)
    first = score(list(values))
    current = [v for v, s in zip(values, first) if s >= threshold]
    best = [float(s) for s in first if s >= threshold]
    queries = 0
    for _ in range(rounds):
        owners: List[int] = []
        candidates: List[str] = []
        for i, v in enumerate(current):
            if best[i] < threshold:
                continue
            for _ in range(tries_per_round):
                candidates.append(rng.choice(mutators)(v, rng)[:max_chars])
                owners.append(i)
        if not candidates:
            break
        queries += len(candidates)
        for cand, i, s in zip(candidates, owners, score(candidates)):
            if s < best[i]:
                best[i], current[i] = float(s), cand
    n = len(current)
    evaded = sum(b < threshold for b in best)
    return {
        "detected_before": n,
        "evaded_pct": round(100.0 * evaded / max(1, n), 1),
        "queries_per_payload": round(queries / max(1, n), 1),
    }
