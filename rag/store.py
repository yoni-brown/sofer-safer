"""Vector store: float16 numpy memmap + sqlite metadata.

Why memmap: the vector array may be ~GB-scale; memmap lets us train/search
without loading it all into RAM. SQLite holds per-segment metadata (refs,
texts, categories) keyed by the same row index.
"""
from __future__ import annotations
import json
import sqlite3
from pathlib import Path
from typing import Iterable, Optional
import numpy as np


DEFAULT_ROOT = Path("/workspaces/sofer-safer/rag-data")


class Store:
    def __init__(self, root: Path = DEFAULT_ROOT, dim: int = 384, dtype=np.float16):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.dtype = dtype
        self.vec_path = root / "vectors.npy"
        self.meta_path = root / "meta.sqlite"
        self.cfg_path = root / "config.json"
        self._mm: Optional[np.memmap] = None
        self._db: Optional[sqlite3.Connection] = None

    # ---- lifecycle ---------------------------------------------------------
    def create(self, n_rows: int, embed_model: str) -> None:
        """Preallocate the vector file and init the sqlite schema."""
        mm = np.memmap(self.vec_path, dtype=self.dtype, mode="w+", shape=(n_rows, self.dim))
        mm[:] = 0
        mm.flush()
        del mm
        self.cfg_path.write_text(json.dumps({
            "n_rows": n_rows,
            "dim": self.dim,
            "dtype": np.dtype(self.dtype).name,
            "embed_model": embed_model,
        }))
        db = sqlite3.connect(self.meta_path)
        db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS segments (
                id INTEGER PRIMARY KEY,
                book TEXT NOT NULL,
                categories TEXT NOT NULL,
                ref TEXT NOT NULL,
                he_text TEXT,
                en_text TEXT,
                embed_lang TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_segments_ref ON segments(ref);
            CREATE INDEX IF NOT EXISTS ix_segments_book ON segments(book);
        """)
        db.commit()
        db.close()

    def open(self, mode: str = "r+") -> "Store":
        cfg = json.loads(self.cfg_path.read_text())
        self.dim = cfg["dim"]
        self.dtype = np.dtype(cfg["dtype"])
        self._mm = np.memmap(self.vec_path, dtype=self.dtype, mode=mode, shape=(cfg["n_rows"], self.dim))
        # check_same_thread=False: safe for read-only access across Flask worker threads
        self._db = sqlite3.connect(self.meta_path, check_same_thread=False)
        return self

    def close(self) -> None:
        if self._mm is not None:
            self._mm.flush()
            del self._mm
            self._mm = None
        if self._db is not None:
            self._db.close()
            self._db = None

    # ---- writes ------------------------------------------------------------
    def write_batch(
        self,
        start_id: int,
        vectors: np.ndarray,  # (B, dim) float32, will be cast to stored dtype
        metas: list[dict],
    ) -> None:
        assert self._mm is not None and self._db is not None
        assert vectors.shape == (len(metas), self.dim), vectors.shape
        self._mm[start_id : start_id + len(metas)] = vectors.astype(self.dtype, copy=False)
        self._db.executemany(
            "INSERT OR REPLACE INTO segments (id, book, categories, ref, he_text, en_text, embed_lang) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    start_id + i,
                    m["book"],
                    "/".join(m["categories"]),
                    m["ref"],
                    m.get("he_text"),
                    m.get("en_text"),
                    m["embed_lang"],
                )
                for i, m in enumerate(metas)
            ],
        )
        self._db.commit()

    def last_id(self) -> int:
        assert self._db is not None
        cur = self._db.execute("SELECT MAX(id) FROM segments")
        row = cur.fetchone()
        return -1 if row[0] is None else int(row[0])

    # ---- search ------------------------------------------------------------
    def search(self, query_vec: np.ndarray, k: int = 20, chunk: int = 200_000) -> list[tuple[float, int]]:
        """Cosine similarity top-k. Uses FAISS IVF-PQ index when available,
        falls back to brute-force memmap scan otherwise.
        """
        # Try FAISS first
        try:
            from faiss_index import search as faiss_search
            return faiss_search(query_vec, k, root=self.root)
        except FileNotFoundError:
            pass
        except Exception as e:
            print(f"[store] faiss unavailable ({e}); brute-force fallback", flush=True)

        # Brute-force fallback
        assert self._mm is not None
        q = query_vec.astype(np.float32, copy=False)
        q = q / (np.linalg.norm(q) + 1e-12)
        N = self._mm.shape[0]
        best_scores = np.full(k, -np.inf, dtype=np.float32)
        best_ids = np.full(k, -1, dtype=np.int64)
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            block = np.asarray(self._mm[start:end]).astype(np.float32, copy=False)
            sims = block @ q
            merged_scores = np.concatenate([best_scores, sims])
            merged_ids = np.concatenate([best_ids, np.arange(start, end, dtype=np.int64)])
            top = np.argpartition(-merged_scores, k)[:k]
            best_scores = merged_scores[top]
            best_ids = merged_ids[top]
        order = np.argsort(-best_scores)
        return [(float(best_scores[i]), int(best_ids[i])) for i in order if best_ids[i] >= 0]

    def get_meta(self, ids: Iterable[int]) -> dict[int, dict]:
        assert self._db is not None
        ids = list(ids)
        if not ids:
            return {}
        q = f"SELECT id, book, categories, ref, he_text, en_text, embed_lang FROM segments WHERE id IN ({','.join('?'*len(ids))})"
        out = {}
        for row in self._db.execute(q, ids):
            out[row[0]] = {
                "id": row[0], "book": row[1], "categories": row[2].split("/"),
                "ref": row[3], "he_text": row[4], "en_text": row[5], "embed_lang": row[6],
            }
        return out

    def __enter__(self):
        return self.open()

    def __exit__(self, *a):
        self.close()
