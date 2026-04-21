"""Extract verse-level segments from Sefaria merged.json files.

A Segment pairs Hebrew (source) and English (translation) at the same ref
(e.g. 'Genesis 1:1'). Books that are Hebrew-only or English-only still emit
segments; the missing language is None.

We walk by book directory so Hebrew and English line up positionally at the
same index path within the nested `text` list.
"""
from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Iterator, NamedTuple, Optional
from bs4 import BeautifulSoup


DATA_ROOT = Path("/workspaces/sofer-safer/sefaria-data/json")

_TAG_RE = re.compile(r"<[^>]+>")


class Segment(NamedTuple):
    book: str                       # e.g. "Genesis"
    categories: tuple[str, ...]     # ("Tanakh", "Torah")
    ref: str                        # "Genesis 1:1"
    he_text: Optional[str]
    en_text: Optional[str]


def _strip_html(s: str) -> str:
    if not s:
        return ""
    if "<" not in s:
        return re.sub(r"\s+", " ", s).strip()
    stripped = _TAG_RE.sub("", s)
    if "&" not in stripped:
        return re.sub(r"\s+", " ", stripped).strip()
    return re.sub(r"\s+", " ", BeautifulSoup(s, "html.parser").get_text()).strip()


def _walk(text, path: list[int]) -> Iterator[tuple[tuple[int, ...], str]]:
    if isinstance(text, str):
        yield tuple(path), text
    elif isinstance(text, list):
        for i, v in enumerate(text):
            yield from _walk(v, path + [i])


def _ref_of(book: str, idx: tuple[int, ...]) -> str:
    if not idx:
        return book
    return f"{book} " + ":".join(str(i + 1) for i in idx)


def _load_leaves(path: Path) -> dict[tuple[int, ...], str]:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    text = d.get("text")
    if text is None:
        return {}
    return {idx: _strip_html(s) for idx, s in _walk(text, [])}


def _book_dirs(root: Path) -> Iterator[Path]:
    """Yield every book directory — i.e., the dir that contains 'Hebrew' and/or 'English' subdirs."""
    # A book dir is identified by having at least one language subdir with merged.json.
    # We walk by finding merged.json files and climbing one level (language), one more (book).
    seen = set()
    for p in root.rglob("merged.json"):
        book_dir = p.parent.parent  # .../<book>/<lang>/merged.json -> .../<book>
        if book_dir in seen:
            continue
        seen.add(book_dir)
        yield book_dir


def iter_segments(min_chars: int = 4, root: Path = DATA_ROOT) -> Iterator[Segment]:
    """Walk the whole json/ tree and yield paired-language Segments per book."""
    for book_dir in _book_dirs(root):
        rel = book_dir.relative_to(root).parts
        if len(rel) < 1:
            continue
        book = rel[-1]
        categories = tuple(rel[:-1])

        he_path = book_dir / "Hebrew" / "merged.json"
        en_path = book_dir / "English" / "merged.json"
        he = _load_leaves(he_path) if he_path.exists() else {}
        en = _load_leaves(en_path) if en_path.exists() else {}
        keys = set(he) | set(en)
        if not keys:
            continue
        for idx in sorted(keys):
            he_t = he.get(idx)
            en_t = en.get(idx)
            # Require at least one non-empty side
            if (not he_t or len(he_t) < min_chars) and (not en_t or len(en_t) < min_chars):
                continue
            yield Segment(
                book=book,
                categories=categories,
                ref=_ref_of(book, idx),
                he_text=he_t if he_t and len(he_t) >= min_chars else None,
                en_text=en_t if en_t and len(en_t) >= min_chars else None,
            )


if __name__ == "__main__":
    import sys
    count = 0
    he_only = en_only = both = 0
    for s in iter_segments():
        if s.he_text and s.en_text: both += 1
        elif s.he_text: he_only += 1
        else: en_only += 1
        count += 1
        if count <= 3:
            print(f"  {s.ref}")
            if s.he_text: print(f"    HE: {s.he_text[:80]}")
            if s.en_text: print(f"    EN: {s.en_text[:80]}")
    print(f"\nTOTAL segments: {count:,}  (both: {both:,}  he-only: {he_only:,}  en-only: {en_only:,})")
