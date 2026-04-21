"""SQLite FTS5 BM25 lexical index over normalized Hebrew + English text.

Why: static embeddings often miss short, literal matches — e.g. a query like
"ואהבת לרעך כמוך" should return Lev 19:18 at rank 1, but a 4-word verse can
lose to longer semantically-similar passages. FTS5 with BM25 excels at that.

Design:
- Normalize Hebrew (strip niqqud/cantillation, collapse finals) before indexing.
- Store the join key (`seg_id`, the same id used in the vector store).
- FTS5 default `unicode61` tokenizer handles unicode word boundaries well for
  Hebrew; after diacritic stripping, it's effectively a clean word tokenizer.
- Output is (score, seg_id) pairs. Scores are negative (smaller = more relevant
  in FTS5); we flip sign so bigger = better to match the semantic side.
"""
from __future__ import annotations
import re
import sqlite3
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from hebrew import normalize


DEFAULT_DB = Path("/workspaces/sofer-safer/rag-data/bm25.sqlite")
META_DB = Path("/workspaces/sofer-safer/rag-data/meta.sqlite")


def build(db_path: Path = DEFAULT_DB, meta_path: Path = META_DB) -> None:
    """Read all segments from the metadata DB, normalize, insert into FTS5."""
    if db_path.exists():
        db_path.unlink()
    db = sqlite3.connect(db_path)
    db.executescript("""
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = MEMORY;
        CREATE VIRTUAL TABLE segments_fts USING fts5(
            he_norm, en_norm, book, ref UNINDEXED,
            tokenize='unicode61 remove_diacritics 2'
        );
    """)

    meta = sqlite3.connect(meta_path)
    total = meta.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
    print(f"indexing {total:,} segments ...", flush=True)

    cur = meta.execute(
        "SELECT id, book, ref, he_text, en_text FROM segments"
    )
    t = time.time()
    batch = []
    n = 0
    for row in cur:
        seg_id, book, ref, he, en = row
        batch.append((
            str(seg_id),  # FTS5 rowid; we reuse it via UNINDEXED/virtual
            normalize(he),
            normalize(en, collapse_finals=False),
            book or "",
            ref or "",
        ))
        if len(batch) >= 5000:
            db.executemany(
                "INSERT INTO segments_fts(rowid, he_norm, en_norm, book, ref) VALUES (?, ?, ?, ?, ?)",
                batch,
            )
            n += len(batch)
            batch = []
            if n % 100_000 == 0:
                print(f"  {n:,}/{total:,}  ({time.time()-t:.1f}s)", flush=True)
    if batch:
        db.executemany(
            "INSERT INTO segments_fts(rowid, he_norm, en_norm, book, ref) VALUES (?, ?, ?, ?, ?)",
            batch,
        )
        n += len(batch)
    db.commit()
    print(f"  {n:,}/{total:,} indexed  ({time.time()-t:.1f}s total)")

    print("optimizing ...", flush=True)
    t = time.time()
    db.execute("INSERT INTO segments_fts(segments_fts) VALUES ('optimize')")
    db.commit()
    db.close()
    size_mb = db_path.stat().st_size / 1e6
    print(f"done.  {size_mb:.0f} MB  ({time.time()-t:.1f}s optimize)")


_DB_CACHE = {}


def _open(path: Path = DEFAULT_DB) -> sqlite3.Connection:
    key = str(path)
    if key not in _DB_CACHE:
        # check_same_thread=False: read-only query access from Flask worker threads.
        # SQLite can safely serve concurrent SELECTs from one connection when opened r/o.
        _DB_CACHE[key] = sqlite3.connect(
            f"file:{path}?mode=ro", uri=True, check_same_thread=False
        )
    return _DB_CACHE[key]


_WORD_RE = re.compile(r"[^\w֐-׿]+")  # split on non-word (but keep Hebrew block)

def _tokens(text: str) -> list[str]:
    """Split normalized text into FTS5-safe tokens. Skips FTS5 reserved words
    (OR, NOT, AND, NEAR) which would otherwise be parsed as operators."""
    if not text:
        return []
    tokens = _WORD_RE.split(text)
    reserved = {"or", "and", "not", "near"}
    return [t for t in tokens if t and t.lower() not in reserved]


def search(query: str, k: int = 50, path: Path = DEFAULT_DB) -> list[tuple[float, int]]:
    """BM25 search. Normalizes the query both ways (Hebrew final-form collapsed
    and plain) and ORs all resulting tokens. Returns (score, seg_id) with score
    flipped so bigger is better."""
    db = _open(path)
    he_tokens = _tokens(normalize(query, collapse_finals=True))
    en_tokens = _tokens(normalize(query, collapse_finals=False))
    seen = set()
    all_tokens = []
    for t in he_tokens + en_tokens:
        if t not in seen:
            seen.add(t); all_tokens.append(t)
    if not all_tokens:
        return []
    # Quote each token individually; OR across. Avoids operator collisions.
    fts_query = " OR ".join(f'"{t}"' for t in all_tokens)
    try:
        rows = db.execute(
            "SELECT rowid, bm25(segments_fts) FROM segments_fts "
            "WHERE segments_fts MATCH ? ORDER BY bm25(segments_fts) LIMIT ?",
            (fts_query, k),
        ).fetchall()
    except sqlite3.OperationalError as e:
        print(f"[bm25] query failed: {e}; tokens={all_tokens[:5]}...")
        return []
    return [(-float(score), int(rowid)) for rowid, score in rows]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query", nargs="+")
    ap.add_argument("-k", type=int, default=10)
    args = ap.parse_args()
    if args.build:
        build()
    if args.query:
        q = " ".join(args.query)
        import sqlite3
        meta = sqlite3.connect(META_DB)
        for score, seg_id in search(q, k=args.k):
            row = meta.execute(
                "SELECT book, ref, he_text, en_text FROM segments WHERE id=?", (seg_id,)
            ).fetchone()
            if row:
                book, ref, he, en = row
                print(f"[{score:+.2f}] {ref}  ({book})")
                if he: print(f"   HE: {he[:120]}")
                if en: print(f"   EN: {en[:120]}")
                print()
