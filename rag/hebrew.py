"""Hebrew text normalization for BM25 matching.

Jewish texts on Sefaria wildly vary in how they vocalize:
- Masoretic Tanakh has full niqqud + cantillation (te'amim).
- Mishnah/Talmud is usually unvowelized.
- Commentaries may or may not vowelize quoted verses.

For lexical retrieval we strip niqqud, cantillation, and maqaf so that the
same word matches across all sources. Final-form letters are normalized to
their non-final equivalents so "ירושלם" and "ירושלים" behave.
"""
from __future__ import annotations
import re
import unicodedata


# Unicode blocks for Hebrew diacritics:
#   Niqqud (vowel points): U+05B0–U+05BC, U+05C1, U+05C2, U+05C7
#   Te'amim (cantillation): U+0591–U+05AF
#   Also: U+05BD (meteg), U+05BF (rafe), U+05C0 (paseq), U+05C3 (sof pasuq), U+05C4-5 (upper/lower punctum)
_DIACRITIC_RE = re.compile(
    "[֑-ֽֿ֯׀׃-ְׇׅ-ּׁׂ]"
)

# maqaf (־), sof pasuq (׃), gershayim (״), geresh (׳) — keep or strip?
# We strip maqaf and sof pasuq (punctuation), keep geresh / gershayim since
# they're used inside abbreviations like ר״ת, ר׳ י׳.
_PUNCT_RE = re.compile(r"[־׃׳״׆]")

_FINAL_MAP = str.maketrans({"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"})


def normalize(text: str | None, *, collapse_finals: bool = True) -> str:
    """Return a canonical form usable for lexical matching.

    - Strips niqqud and cantillation
    - Strips maqaf + sof pasuq
    - Collapses final-form letters (optional — default on)
    - NFKC-normalizes and lower-cases non-Hebrew
    - Collapses whitespace
    """
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = _DIACRITIC_RE.sub("", s)
    s = _PUNCT_RE.sub(" ", s)
    if collapse_finals:
        s = s.translate(_FINAL_MAP)
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


if __name__ == "__main__":
    samples = [
        "וְאָהַבְתָּ֥ לְרֵעֲךָ֖ כָּמ֑וֹךָ",
        "בְּרֵאשִׁ֖ית בָּרָ֣א אֱלֹהִ֑ים",
        "ירושלים של זהב",
        "רמב\"ם הלכות תשובה",
    ]
    for s in samples:
        print(f"{s!r:<60} -> {normalize(s)!r}")
