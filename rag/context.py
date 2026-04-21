"""Context expansion: given a retrieved segment, fetch the previous and next
segment in the same book so the reader sees the hit with its surrounding text.

A ref like 'Genesis 1:1' is a colon-separated path of 1-indexed coordinates
within a book. The simplest and robust way to find neighbors is to look up
segments whose refs share the same book + parent path and differ in the last
coordinate by ±1.
"""
from __future__ import annotations
import re
import sqlite3
from pathlib import Path


META_DB = Path("/workspaces/sofer-safer/rag-data/meta.sqlite")


_REF_RE = re.compile(r"^(?P<book>.+?)\s(?P<path>[\d:]+)$")


def _parse_ref(ref: str) -> tuple[str, list[int]] | None:
    m = _REF_RE.match(ref.strip())
    if not m:
        return None
    try:
        path = [int(x) for x in m.group("path").split(":")]
    except ValueError:
        return None
    return m.group("book"), path


def _ref_of(book: str, path: list[int]) -> str:
    return f"{book} " + ":".join(str(x) for x in path)


def neighbors(meta: dict, *, span: int = 1, db_path: Path = META_DB) -> dict:
    """Return {'prev': [...], 'next': [...]} lists of neighbor segment dicts
    (possibly empty). Uses sibling refs in the same parent path only.
    """
    parsed = _parse_ref(meta.get("ref", ""))
    if parsed is None or not parsed[1]:
        return {"prev": [], "next": []}
    book, path = parsed
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    out = {"prev": [], "next": []}
    for delta, bucket in ((-1, "prev"), (+1, "next")):
        for step in range(1, span + 1):
            sibling = path.copy()
            sibling[-1] += delta * step
            if sibling[-1] < 1:
                break
            ref = _ref_of(book, sibling)
            row = db.execute(
                "SELECT book, categories, ref, he_text, en_text FROM segments "
                "WHERE book=? AND ref=? LIMIT 1",
                (book, ref),
            ).fetchone()
            if not row:
                break
            out[bucket].append({
                "book": row[0],
                "categories": (row[1] or "").split("/"),
                "ref": row[2],
                "he_text": row[3],
                "en_text": row[4],
            })
    out["prev"].reverse()
    db.close()
    return out
