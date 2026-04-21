"""Minimal Flask server for the Sefaria RAG.

Loads the embedding model, FAISS index, and SQLite stores once at startup
so every search hits warm state. Plain hybrid search is ~50ms after warm-up;
'contrast' (idea) mode spawns claude -p and takes ~90s.
"""
from __future__ import annotations
import json
import os
import sys
import time
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory, Response, stream_with_context

os.environ.setdefault("OMP_NUM_THREADS", "2")

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from store import Store, DEFAULT_ROOT
from filters import Filters
from search import embed_one, retrieve
from rerank import rerank as llm_rerank, split_stance, generate_counter_claim
from versions import load as load_versions


app = Flask(__name__, static_folder=None)  # we serve /static ourselves
WEB_DIR = ROOT / "web"


# --- warm state ---------------------------------------------------------
print("warming RAG ...", flush=True)
t0 = time.time()
STORE = Store(DEFAULT_ROOT)
STORE.open(mode="r")
EN_VERSIONS = load_versions()
print(f"  loaded {len(EN_VERSIONS):,} book→translation labels", flush=True)
# model + faiss/bm25 lazy-load on first request; do one throwaway query to warm everything
try:
    _ = embed_one("warm")
    _ = STORE.search(embed_one("warm"), k=5)
    from bm25 import search as bm25_search
    _ = bm25_search("warm", k=5)
    print(f"  ready ({time.time()-t0:.1f}s)", flush=True)
except Exception as e:
    print(f"  partial warm-up ({e}); will lazy-load on first request", flush=True)


# --- routes -------------------------------------------------------------
@app.after_request
def _cors(resp):
    # Allow any origin to hit the read-only search endpoints. The page is public
    # anyway; this just lets a launcher on github.io detect liveness.
    resp.headers["Access-Control-Allow-Origin"] = "*"
    return resp


@app.get("/ping")
def ping():
    return jsonify({"ok": True, "app": "sefaria-search"})


@app.get("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/static/<path:relpath>")
def static_asset(relpath: str):
    return send_from_directory(WEB_DIR / "static", relpath)


@app.get("/fonts/<path:relpath>")
def font_asset(relpath: str):
    return send_from_directory(WEB_DIR / "fonts", relpath)


@app.get("/api/search")
def search_api():
    q = (request.args.get("q") or "").strip()
    if not q:
        return jsonify({"hits": [], "elapsed_ms": 0})
    k = int(request.args.get("k") or 15)
    category = request.args.getlist("category") or None
    not_category = request.args.getlist("not_category") or None
    filters = Filters(
        include_categories=category,
        exclude_categories=not_category,
    )

    t = time.time()
    hits = retrieve(STORE, q, k, filters=filters, hybrid=True, over_retrieve=4)
    return jsonify({
        "hits": [_serialize_hit(h) for h in hits],
        "elapsed_ms": int((time.time() - t) * 1000),
        "mode": "search",
    })


@app.get("/api/idea")
def idea_api():
    """Streamed NDJSON. Each phase emits one JSON object on its own line so
    the Codespaces forwarding proxy sees bytes flowing and doesn't time out
    (~60-90s cap on this path). The browser reads chunks and updates a
    progress line in the UI."""
    q = (request.args.get("q") or "").strip()
    pool = int(request.args.get("pool") or 30)
    min_score = float(request.args.get("min_score") or 2.0)

    def stream():
        if not q:
            yield json.dumps({"phase": "done", "supporting": [], "contradicting": []}) + "\n"
            return

        t0 = time.time()
        yield json.dumps({"phase": "counter", "msg": "writing counter-claim..."}) + "\n"
        counter = generate_counter_claim(q) or f"the opposite of: {q}"
        yield json.dumps({"phase": "counter_done", "counter_claim": counter,
                          "elapsed_ms": int((time.time()-t0)*1000)}) + "\n"

        yield json.dumps({"phase": "retrieve", "msg": "retrieving candidates..."}) + "\n"
        pro_hits = retrieve(STORE, q, pool // 2, filters=Filters(), hybrid=True, over_retrieve=4)
        con_hits = retrieve(STORE, counter, pool // 2, filters=Filters(), hybrid=True, over_retrieve=4)
        seen = set()
        cand: list[dict] = []
        for h in pro_hits + con_hits:
            key = (h["book"], h["ref"])
            if key in seen:
                continue
            seen.add(key)
            cand.append(h)
        yield json.dumps({"phase": "retrieve_done", "n_candidates": len(cand),
                          "elapsed_ms": int((time.time()-t0)*1000)}) + "\n"

        yield json.dumps({"phase": "rerank",
                          "msg": f"asking Claude to rate {len(cand)} sources..."}) + "\n"
        ranked = llm_rerank(q, cand)
        supporting, contradicting = split_stance(ranked, k=len(ranked), min_score=min_score)
        yield json.dumps({
            "phase": "done",
            "supporting": [_serialize_hit(h) for h in supporting],
            "contradicting": [_serialize_hit(h) for h in contradicting],
            "counter_claim": counter,
            "elapsed_ms": int((time.time() - t0) * 1000),
            "mode": "idea",
        }) + "\n"

    return Response(
        stream_with_context(stream()),
        mimetype="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # hint to upstream proxies: don't buffer
        },
    )


def _serialize_hit(h: dict) -> dict:
    book = h.get("book")
    return {
        "book": book,
        "categories": h.get("categories") or [],
        "ref": h.get("ref"),
        "he_text": h.get("he_text"),
        "en_text": h.get("en_text"),
        "en_version": EN_VERSIONS.get(book) if book else None,
        "score": h.get("score"),
        "support": h.get("support"),
        "contradict": h.get("contradict"),
        "note": h.get("note"),
        "signals": h.get("signals") or {},
    }


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    print(f"listening on http://{host}:{port}", flush=True)
    # debug=False so we don't reload (reloading would reload the model, 8s cost)
    app.run(host=host, port=port, debug=False, threaded=True)
