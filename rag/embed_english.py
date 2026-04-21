"""Second-pass: index the English text for every segment that had BOTH languages.

The main run embedded Hebrew (source) when it existed. That weakens English-
query recall on bilingual segments — static multilingual embeddings like
potion don't fully align Hebrew and English in the same vector space. We
append English vectors for those ~277K segments so English queries hit their
English translations directly; Hebrew-only segments stay Hebrew-indexed.
"""
from __future__ import annotations
import os
import sys
import time
from pathlib import Path
from typing import Iterator

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from chunker import iter_segments, Segment
from store import Store, DEFAULT_ROOT


BATCH = 512


def main() -> None:
    from model2vec import StaticModel

    store = Store(DEFAULT_ROOT)
    store.open(mode="r+")
    assert store._db is not None and store._mm is not None
    cur = store._db.execute(
        "SELECT COUNT(*) FROM segments WHERE embed_lang='he' AND en_text IS NOT NULL AND length(en_text) >= 4"
    )
    n_to_add = cur.fetchone()[0]
    print(f"bilingual segments to add English-side embeddings for: {n_to_add:,}")

    # Existing n_rows in config
    import json
    cfg_path = store.cfg_path
    cfg = json.loads(cfg_path.read_text())
    old_n = cfg["n_rows"]
    new_n = old_n + n_to_add
    print(f"resizing store rows: {old_n:,} -> {new_n:,}")

    # Close existing memmap, resize file on disk, reopen with new shape
    store.close()
    # Extend file
    dim = cfg["dim"]
    dtype = np.dtype(cfg["dtype"])
    extra_bytes = n_to_add * dim * dtype.itemsize
    with open(store.vec_path, "ab") as f:
        f.truncate(os.path.getsize(store.vec_path) + extra_bytes)
    cfg["n_rows"] = new_n
    cfg_path.write_text(json.dumps(cfg))

    store = Store(DEFAULT_ROOT)
    store.open(mode="r+")

    print("loading model ...", flush=True)
    model = StaticModel.from_pretrained(cfg["embed_model"])

    # Stream bilingual segments from sqlite (not from chunker — we need same ID alignment)
    assert store._db is not None and store._mm is not None
    rows = store._db.execute(
        "SELECT id, book, categories, ref, en_text, he_text FROM segments "
        "WHERE embed_lang='he' AND en_text IS NOT NULL AND length(en_text) >= 4 "
        "ORDER BY id"
    ).fetchall()
    print(f"streaming {len(rows):,} rows ...", flush=True)

    cur_id = old_n
    t_last = time.time()
    done_since = 0
    for start in range(0, len(rows), BATCH):
        chunk = rows[start : start + BATCH]
        texts = [f"{r[1]} — {r[4]}" for r in chunk]
        metas = [
            {
                "book": r[1],
                "categories": r[2].split("/"),
                "ref": r[3],
                "he_text": r[5],
                "en_text": r[4],
                "embed_lang": "en",
            }
            for r in chunk
        ]
        vecs = model.encode(texts, batch_size=BATCH, show_progress_bar=False)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = vecs / np.clip(norms, 1e-12, None)
        store.write_batch(cur_id, vecs.astype(np.float32), metas)
        cur_id += len(chunk)
        done_since += len(chunk)
        now = time.time()
        if now - t_last > 10:
            rate = done_since / (now - t_last)
            eta = (len(rows) - (cur_id - old_n)) / max(rate, 1e-9)
            print(f"  {cur_id-old_n:,}/{len(rows):,}  rate={rate:.0f} seg/s  eta={eta/60:.1f} min", flush=True)
            done_since = 0
            t_last = now

    store.close()
    print(f"done. final total rows: {cur_id:,}")


if __name__ == "__main__":
    main()
