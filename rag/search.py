"""Search CLI for the Sefaria RAG.

Retrieval pipeline (default = hybrid):
  1. Semantic: query embedded with potion-multilingual, top-N from FAISS IVF-PQ.
  2. Lexical: BM25 over normalized Hebrew + English, top-N from SQLite FTS5.
  3. Reciprocal Rank Fusion merges the two rankings.
  4. Metadata filters drop irrelevant categories/books.
  5. Dedupe by ref (bilingual segments can appear on both sides).
  6. Optional LLM rerank (--rerank / --idea) via `claude -p` batched call.
  7. Optional context expansion (--context N) shows +/- N neighbor segments.
"""
from __future__ import annotations
import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2")

sys.path.insert(0, str(Path(__file__).parent))
from store import Store, DEFAULT_ROOT
from rerank import rerank as llm_rerank, split_stance, generate_counter_claim
from hybrid import hybrid_retrieve
from filters import Filters, from_args
from context import neighbors


_MODEL = None
def _load_model():
    global _MODEL
    if _MODEL is None:
        from model2vec import StaticModel
        _MODEL = StaticModel.from_pretrained("minishlab/potion-multilingual-128M")
    return _MODEL


def embed_one(text: str) -> np.ndarray:
    m = _load_model()
    v = m.encode([text], show_progress_bar=False)[0]
    v = v / (np.linalg.norm(v) + 1e-12)
    return v.astype(np.float32)


# ---- formatting --------------------------------------------------------

def _trim(s: str, n: int) -> str:
    s = s or ""
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + "…"


def format_hit(meta: dict, *, max_chars: int = 260, show_llm: bool = False) -> str:
    cats = " / ".join(meta["categories"]) if meta.get("categories") else ""
    score = meta.get("score", 0.0)
    head_bits = []
    if show_llm and meta.get("support") is not None:
        head_bits.append(f"sup={meta['support']:.0f}/10 con={meta['contradict']:.0f}/10")
    signals = meta.get("signals") or {}
    if signals.get("sem_rank") is not None or signals.get("bm_rank") is not None:
        sr = signals.get("sem_rank")
        br = signals.get("bm_rank")
        head_bits.append(f"sem#{sr if sr is not None else '-'} bm#{br if br is not None else '-'}")
    else:
        head_bits.append(f"sim={score:.2f}")
    head = f"[{' | '.join(head_bits)}] {meta['ref']}   ({cats})"
    lines = [head]
    if show_llm and meta.get("note"):
        lines.append(f"  → {meta['note']}")
    if meta.get("he_text"):
        lines.append(f"  HE: {_trim(meta['he_text'], max_chars)}")
    if meta.get("en_text"):
        lines.append(f"  EN: {_trim(meta['en_text'], max_chars)}")
    return "\n".join(lines)


def format_with_context(meta: dict, nbrs: dict, *, max_chars: int = 260, show_llm: bool = False) -> str:
    out = [format_hit(meta, max_chars=max_chars, show_llm=show_llm)]
    ctx_chars = max(120, max_chars // 2)
    for n in nbrs.get("prev", []):
        body = n.get("he_text") or n.get("en_text") or ""
        out.append(f"    ⟵ {n['ref']}: {_trim(body, ctx_chars)}")
    for n in nbrs.get("next", []):
        body = n.get("he_text") or n.get("en_text") or ""
        out.append(f"    ⟶ {n['ref']}: {_trim(body, ctx_chars)}")
    return "\n".join(out)


# ---- retrieval --------------------------------------------------------

def retrieve(
    store: Store,
    query: str,
    k: int,
    *,
    filters: Filters,
    hybrid: bool = True,
    over_retrieve: int = 4,
) -> list[dict]:
    """Run the retrieval pipeline and return up to k filtered, deduped hits."""
    pool = k * over_retrieve
    qv = embed_one(query)
    if hybrid:
        raw = hybrid_retrieve(store, qv, query, k=pool)
        raw_ids = [seg_id for _, seg_id, _ in raw]
        signals_by_id = {seg_id: sigs for _, seg_id, sigs in raw}
    else:
        hits = store.search(qv, k=pool)
        raw_ids = [seg_id for _, seg_id in hits]
        signals_by_id = {seg_id: {"sem_score": score} for score, seg_id in hits}

    metas = store.get_meta(raw_ids)

    # Dedupe by (book, ref) — keep the highest ranked entry (raw preserves rank order)
    seen = set()
    out: list[dict] = []
    for seg_id in raw_ids:
        m = metas.get(seg_id)
        if m is None:
            continue
        if not filters.passes(m):
            continue
        key = (m["book"], m["ref"])
        if key in seen:
            continue
        seen.add(key)
        m = dict(m)
        m["signals"] = signals_by_id.get(seg_id, {})
        # Unified "score" field: for hybrid, use RRF; for pure semantic, cosine
        m["score"] = signals_by_id.get(seg_id, {}).get("sem_score") or 0.0
        out.append(m)
        if len(out) >= k:
            break
    return out


# ---- CLI ---------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Semantic + BM25 + LLM search over Sefaria.")
    ap.add_argument("query", nargs="+", help="search text (an idea or phrase)")
    ap.add_argument("-k", type=int, default=10, help="results to show")
    ap.add_argument("--pool", type=int, default=50,
                    help="candidates to feed to the LLM reranker (default 50)")
    ap.add_argument("--over-retrieve", type=int, default=4,
                    help="retrieve k*this before filtering (default 4)")
    ap.add_argument("--no-hybrid", action="store_true",
                    help="skip BM25 lexical fusion; semantic only")
    ap.add_argument("--rerank", action="store_true",
                    help="LLM rerank via Claude (implied by --idea)")
    ap.add_argument("--idea", action="store_true",
                    help="find both supporting and contradicting sources (LLM)")
    # filters
    ap.add_argument("--category", action="append", help="include-only categories (repeatable)")
    ap.add_argument("--not-category", action="append", help="exclude categories (repeatable)")
    ap.add_argument("--book", action="append", help="restrict to specific book title(s)")
    ap.add_argument("--language", choices=["he", "en"], help="require segment has this language text")
    # display
    ap.add_argument("--context", type=int, default=0, help="show +/- N neighbor segments per hit")
    ap.add_argument("--max-chars", type=int, default=260, help="trim long texts in display")
    args = ap.parse_args()

    query = " ".join(args.query).strip()
    filters = from_args(args)
    store = Store(DEFAULT_ROOT)
    store.open(mode="r")

    t0 = time.time()
    use_llm = args.rerank or args.idea
    hybrid = not args.no_hybrid
    retrieval_k = args.pool if use_llm else args.k

    if args.idea:
        # Use Claude to write a one-sentence counter-claim in a Jewish-text style,
        # then retrieve against BOTH the user's idea and the counter-claim.
        # Union + dedupe gives Claude a pool containing both pro and con sources.
        print(f"  generating counter-claim ...", file=sys.stderr)
        counter = generate_counter_claim(query)
        if counter:
            print(f"  counter-claim: {counter}", file=sys.stderr)
        else:
            counter = f"the opposite of: {query}"
            print(f"  counter-claim generation failed; using template", file=sys.stderr)
        pro_hits = retrieve(store, query, retrieval_k // 2 or 1,
                            filters=filters, hybrid=hybrid,
                            over_retrieve=args.over_retrieve)
        con_hits = retrieve(store, counter, retrieval_k // 2 or 1,
                            filters=filters, hybrid=hybrid,
                            over_retrieve=args.over_retrieve)
        seen_refs = set()
        hits: list[dict] = []
        for h in pro_hits + con_hits:
            key = (h["book"], h["ref"])
            if key in seen_refs:
                continue
            seen_refs.add(key)
            hits.append(h)
    else:
        hits = retrieve(store, query, retrieval_k, filters=filters, hybrid=hybrid,
                        over_retrieve=args.over_retrieve)
    t_ret = time.time() - t0

    if use_llm:
        print(f"  retrieved {len(hits)} candidates in {t_ret:.1f}s "
              f"({'hybrid' if hybrid else 'semantic'}); asking Claude to rerank ...",
              file=sys.stderr)
        hits = llm_rerank(query, hits)

    if args.idea:
        if all(h.get("support") is None for h in hits):
            # rerank failed or wasn't run; fall back: top of hybrid as "supporting",
            # bottom as "contradicting" is noise, so show unranked hits in one bucket
            print(f"\n=== Top candidates (LLM rerank unavailable): {query!r}  ({time.time()-t0:.1f}s) ===", file=sys.stderr)
            for h in hits[:args.k]:
                nbrs = neighbors(h, span=args.context) if args.context else {}
                print(format_with_context(h, nbrs, max_chars=args.max_chars) + "\n")
            store.close()
            return
        supporting, opposing = split_stance(hits, k=args.k)
        total = time.time() - t0
        print(f"\n=== Supporting: {query!r}  ({total:.1f}s) ===")
        for h in supporting:
            nbrs = neighbors(h, span=args.context) if args.context else {}
            print(format_with_context(h, nbrs, max_chars=args.max_chars, show_llm=True) + "\n")
        print(f"=== Contradicting: ===")
        for h in opposing:
            nbrs = neighbors(h, span=args.context) if args.context else {}
            print(format_with_context(h, nbrs, max_chars=args.max_chars, show_llm=True) + "\n")
    else:
        total = time.time() - t0
        tag = ("rerank " if use_llm else "") + ("hybrid" if hybrid else "semantic")
        if filters and not filters.is_empty():
            tag += " +filters"
        print(f"\n=== Top {args.k} ({tag}) for: {query!r}  ({total:.1f}s) ===")
        for h in hits[:args.k]:
            nbrs = neighbors(h, span=args.context) if args.context else {}
            print(format_with_context(h, nbrs, max_chars=args.max_chars, show_llm=use_llm) + "\n")

    store.close()


if __name__ == "__main__":
    main()
