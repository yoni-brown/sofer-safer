"""Embed every Segment in the corpus and write to the Store.

Strategy:
- Model: minishlab/potion-multilingual-128M — a Model2Vec static distillation
  of a multilingual transformer. Inference is a tokenized-word-embedding lookup
  + mean pooling; orders of magnitude faster than a transformer on CPU. Quality
  trade-off is modest for semantic retrieval.
- Per-segment text: Hebrew source if present, else English. Book name is prepended
  as context so books like 'Genesis' have their title in the embedded string.
- Store vectors as float16 on disk; inputs are already normalized.
- Resumable: skips rows already in sqlite by id.
"""
from __future__ import annotations
import os
import sys
import time
from pathlib import Path
from typing import Iterator

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from chunker import iter_segments, Segment
from store import Store, DEFAULT_ROOT


MODEL_NAME = "minishlab/potion-multilingual-128M"
BATCH = 512   # static embeddings are cheap; big batches win on CPU


def segment_embed_input(s: Segment) -> tuple[str, str]:
    if s.he_text:
        return f"{s.book} — {s.he_text}", "he"
    return f"{s.book} — {s.en_text or ''}", "en"


def count_segments() -> int:
    n = 0
    for _ in iter_segments():
        n += 1
    return n


def batched(it: Iterator[Segment], size: int) -> Iterator[list[Segment]]:
    buf: list[Segment] = []
    for s in it:
        buf.append(s)
        if len(buf) >= size:
            yield buf; buf = []
    if buf:
        yield buf


def main(limit: int | None = None, resume: bool = True) -> None:
    from model2vec import StaticModel

    print(f"counting segments ...", flush=True)
    t0 = time.time()
    total = count_segments() if limit is None else limit
    print(f"  total: {total:,}  ({time.time()-t0:.1f}s)", flush=True)

    print(f"loading model {MODEL_NAME} ...", flush=True)
    model = StaticModel.from_pretrained(MODEL_NAME)
    dim = model.dim
    print(f"  dim: {dim}", flush=True)

    store = Store(DEFAULT_ROOT, dim=dim, dtype=np.float16)
    if not store.cfg_path.exists():
        print("creating fresh store ...", flush=True)
        store.create(n_rows=total, embed_model=MODEL_NAME)
    store.open(mode="r+")

    start_id = store.last_id() + 1 if resume else 0
    print(f"starting at id={start_id:,}/{total:,}", flush=True)
    if start_id >= total:
        print("already done.")
        store.close()
        return

    def source() -> Iterator[Segment]:
        for i, s in enumerate(iter_segments()):
            if limit is not None and i >= limit:
                return
            if i < start_id:
                continue
            yield s

    cur_id = start_id
    t_last = time.time()
    done_since = 0
    for batch in batched(source(), BATCH):
        texts, metas = [], []
        for s in batch:
            text, lang = segment_embed_input(s)
            texts.append(text)
            metas.append({
                "book": s.book,
                "categories": list(s.categories),
                "ref": s.ref,
                "he_text": s.he_text,
                "en_text": s.en_text,
                "embed_lang": lang,
            })
        vecs = model.encode(texts, batch_size=BATCH, show_progress_bar=False)
        # normalize for cosine-via-dot search
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = vecs / np.clip(norms, 1e-12, None)
        store.write_batch(cur_id, vecs.astype(np.float32), metas)
        cur_id += len(batch)
        done_since += len(batch)
        now = time.time()
        if now - t_last > 10:
            rate = done_since / (now - t_last)
            eta = (total - cur_id) / max(rate, 1e-9)
            print(f"  {cur_id:,}/{total:,}  rate={rate:.0f} seg/s  eta={eta/60:.1f} min", flush=True)
            done_since = 0
            t_last = now

    store.close()
    print(f"done. total rows: {cur_id:,}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    main(limit=args.limit, resume=not args.no_resume)
