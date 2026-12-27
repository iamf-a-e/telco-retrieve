"""Token-budgeted prompt builder for the TelcoRetrieve Challenge.

Put this file in the root of the telco-retrieve clone and pass
--prompt-builder telco_hooks:prompt to `open-telco-rag challenge export`.
Set PROMPT_BUDGET to try different prompt sizes.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import replace

from open_telco_rag.challenge.prompt import build_prompt
from open_telco_rag.challenge.tokens import count_tokens

BUDGET = int(os.environ.get("PROMPT_BUDGET", "600"))
STOPWORDS = frozenset(
    "a an and are as at be by for from in is it of on or that the this to "
    "what which when with following true false".split()
)


def _words(text):
    return [w for w in re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", text.lower())
            if w not in STOPWORDS]


def _units(text):
    """Split on line breaks and sentence ends, so table rows stay whole."""
    return [u.strip() for u in re.split(r"\n+|(?<=[.;])\s+(?=[A-Z])", text) if u.strip()]


def prompt(question, passages, max_prompt_tokens):
    cap = min(BUDGET, max_prompt_tokens or BUDGET)
    query = set(_words(" ".join([question.question, *question.options.values()])))

    units = [(p, i, u) for p, passage in enumerate(passages)
             for i, u in enumerate(_units(passage.text))]
    df = Counter(w for _, _, u in units for w in set(_words(u)))

    def score(item):
        p, _, unit = item
        words = _words(unit)
        hit = sum(math.log(1 + len(units) / df[w]) for w in query & set(words))
        # Longer units and lower-ranked passages are discounted.
        return hit / (math.sqrt(len(words) + 1) * (1 + 0.15 * p))

    # Room left once the system message, question and options are counted.
    room = cap - build_prompt(question, [], None).n_tokens
    chosen = {}
    for p, i, unit in sorted(units, key=score, reverse=True):
        cost = count_tokens(unit) + 1
        if p not in chosen:
            cost += 20  # passage label: spec number and release
        if cost <= room:
            chosen.setdefault(p, []).append((i, unit))
            room -= cost

    trimmed = [
        replace(passages[p], text="\n".join(u for _, u in sorted(chosen[p])))
        for p in sorted(chosen)
    ]
    return build_prompt(question, trimmed, max_prompt_tokens)
