"""Build a FAISS IVF-Flat index over the existing float16 memmap.

Brute-force cosine over 2M vectors takes ~12s per query. IVF with nlist=1024
and nprobe=16 searches ~1-2% of the corpus per query, dropping latency to
<100ms with negligible recall loss on normalized vectors.
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np


def build(
    root: Path = Path("/workspaces/sofer-safer/rag-data"),
    nlist: int = 1024,
    train_sample: int = 100_000,
    m: int = 32,       # PQ subquantizers (each 256/32 = 8 dims)
    nbits: int = 8,    # PQ code bits (8 = 256 centroids per subquantizer)
    chunk: int = 50_000,
) -> None:
    """Build IVF-PQ on disk. PQ compresses each vector to m*nbits/8 bytes
    (32 bytes for m=32,nbits=8). Total index ~2M*32B + overhead = ~70 MB,
    far smaller than IVFFlat which would need 2GB in RAM at build time."""
    import faiss

    cfg = json.loads((root / "config.json").read_text())
    dim = cfg["dim"]
    n = cfg["n_rows"]
    dtype = np.dtype(cfg["dtype"])
    assert dim % m == 0, f"dim={dim} must be divisible by m={m}"

    print(f"opening memmap: {n:,} x {dim} {dtype}", flush=True)
    mm = np.memmap(root / "vectors.npy", dtype=dtype, mode="r", shape=(n, dim))

    print(f"training on {train_sample:,} sampled vectors (nlist={nlist}, m={m}, nbits={nbits}) ...", flush=True)
    rng = np.random.default_rng(0)
    idx = rng.choice(n, size=train_sample, replace=False)
    idx.sort()
    train = np.asarray(mm[idx]).astype(np.float32, copy=False)
    train /= np.linalg.norm(train, axis=1, keepdims=True).clip(1e-12)

    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT)
    t = time.time()
    index.train(train)
    print(f"  trained in {time.time()-t:.1f}s", flush=True)
    del train

    print(f"adding vectors in {chunk:,}-chunks ...", flush=True)
    t = time.time()
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        block = np.asarray(mm[start:end]).astype(np.float32, copy=False)
        block /= np.linalg.norm(block, axis=1, keepdims=True).clip(1e-12)
        index.add(block)
        if end % 200_000 == 0 or end == n:
            print(f"  {end:,}/{n:,}  ({time.time()-t:.1f}s)", flush=True)

    index.nprobe = 24
    out_path = root / "faiss.ivfpq"
    faiss.write_index(index, str(out_path))
    print(f"wrote {out_path}  ({out_path.stat().st_size/1e6:.0f} MB)")


_INDEX_CACHE = {}


def _load_index(root: Path):
    import faiss
    key = str(root)
    if key not in _INDEX_CACHE:
        path = root / "faiss.ivfpq"
        if not path.exists():
            return None
        _INDEX_CACHE[key] = faiss.read_index(str(path))
    return _INDEX_CACHE[key]


def search(
    query_vec: np.ndarray,
    k: int,
    root: Path = Path("/workspaces/sofer-safer/rag-data"),
    nprobe: int | None = None,
) -> list[tuple[float, int]]:
    """Return top-k (score, id) pairs using the persisted FAISS IVF-PQ index."""
    index = _load_index(root)
    if index is None:
        raise FileNotFoundError("faiss.ivfpq not found — run faiss_index.py first")
    if nprobe is not None:
        index.nprobe = nprobe
    q = query_vec.astype(np.float32, copy=False).reshape(1, -1)
    q /= np.linalg.norm(q, axis=1, keepdims=True).clip(1e-12)
    scores, ids = index.search(q, k)
    return [(float(s), int(i)) for s, i in zip(scores[0], ids[0]) if i >= 0]


if __name__ == "__main__":
    build()
