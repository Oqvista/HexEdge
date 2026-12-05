"""Set catalog built from the footage itself (no static data exists yet for the PBE set).

Shop cards show each champion's name, gold cost and traits, and the traits
panel shows trait names and breakpoints. OCR spellings are clustered,
corrected and voted into a catalog that later stages snap OCR text to. When
the set reaches Data Dragon, names map onto the official ids.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Iterable

from rapidfuzz import fuzz, process

_L_WORD = re.compile(r"\bl(?=[a-z])")


def fix_case(name: str) -> str:
    """Game vocabulary is title case: a word starting with 'l' + lowercase is an OCR'd capital I ("lonic")."""
    return _L_WORD.sub("I", name.strip())


def cluster(spellings: Iterable[str], threshold: float = 80) -> dict[str, str]:
    """Map every spelling to its cluster's most frequent spelling.

    80 % similarity: one wrong letter in a 5-letter name ("Anmie"/"Annie") scores exactly 80.
    """
    counts = Counter(fix_case(s) for s in spellings if s and s.strip())
    reps: list[str] = []
    mapping: dict[str, str] = {}
    for s, _ in counts.most_common():
        hit = process.extractOne(s, reps, scorer=fuzz.ratio, score_cutoff=threshold) if reps else None
        rep = hit[0] if hit else s
        if not hit:
            reps.append(s)
        mapping[s] = rep
    return mapping


def build_catalog(hud_views: list[dict[str, Any]]) -> dict[str, Any]:
    """Champions (name, cost, traits) and traits (name, breakpoints) seen in a session."""
    shop_names, trait_names = [], []
    for v in hud_views:
        for card in v.get("shop") or []:
            if card:
                shop_names.append(card["name"])
                trait_names.extend(card["traits"])
        for t in v.get("traits") or []:
            trait_names.append(t["name"])
    champ_map = cluster(shop_names)
    trait_map = cluster(trait_names)
    champs: dict[str, dict[str, Any]] = defaultdict(lambda: {"seen": 0, "costs": Counter(), "traits": Counter()})
    traits: dict[str, dict[str, Any]] = defaultdict(lambda: {"seen": 0, "chains": Counter()})
    for v in hud_views:
        for card in v.get("shop") or []:
            if not card:
                continue
            c = champs[champ_map[fix_case(card["name"])]]
            c["seen"] += 1
            if card.get("cost"):
                c["costs"][card["cost"]] += 1
            c["traits"][tuple(sorted(trait_map[fix_case(t)] for t in card["traits"]))] += 1
        for t in v.get("traits") or []:
            e = traits[trait_map[fix_case(t["name"])]]
            e["seen"] += 1
            if t.get("detail") and ">" in t["detail"]:
                e["chains"][t["detail"]] += 1
    for card_traits in [k for c in champs.values() for k in c["traits"]]:
        for t in card_traits:
            traits[t]["seen"] += 0  # ensure card-only traits exist
    return {
        "source": "ocr of shop cards and traits panel",
        "champions": sorted(({"name": n, "seen": c["seen"],
                              "cost": c["costs"].most_common(1)[0][0] if c["costs"] else None,
                              "traits": list(c["traits"].most_common(1)[0][0]) if c["traits"] else []}
                             for n, c in champs.items()), key=lambda d: d["name"]),
        "traits": sorted(({"name": n, "seen": t["seen"],
                           "breakpoints": [int(x) for x in t["chains"].most_common(1)[0][0].split(">") if x.isdigit()]
                           if t["chains"] else None} for n, t in traits.items()), key=lambda d: d["name"]),
    }


def snap(text: str, vocabulary: list[str], cutoff: float = 80) -> tuple[str | None, float]:
    """Closest catalog name for an OCR string, with a 0..1 score (None below ``cutoff``)."""
    if not vocabulary or not text:
        return None, 0.0
    hit = process.extractOne(fix_case(text), vocabulary, scorer=fuzz.ratio, score_cutoff=cutoff)
    return (hit[0], round(hit[1] / 100, 3)) if hit else (None, 0.0)
