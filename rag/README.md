# Sefaria RAG

Semantic + lexical + LLM-reranked search over the whole Sefaria library
(1.77M paired Hebrew/English segments, Tanakh through Acharonim and modern
commentary). Hebrew is displayed primary, English secondary. Queries can be
either (or mixed).

## Retrieval pipeline

1. **Semantic retrieval** — query embedded with `potion-multilingual-128M`,
   top-N via FAISS IVF-PQ (~5ms).
2. **Lexical retrieval** — BM25 over SQLite FTS5 on niqqud/cantillation-
   stripped Hebrew + English (~20ms).
3. **Reciprocal rank fusion** blends the two.
4. **Metadata filters** drop out-of-scope categories / books.
5. **Dedupe** by (book, ref) — bilingual segments show once.
6. **LLM rerank (optional)** — batched `claude -p` call scores each
   candidate 0–10 for support & contradiction of the query.
7. **Context expansion (optional)** — show +/- N neighbor segments.

## Layout

- [chunker.py](chunker.py) — walks `sefaria-data/json/**/merged.json`, pairs HE+EN at each ref.
- [hebrew.py](hebrew.py) — normalize HE (strip niqqud/te'amim, collapse finals).
- [store.py](store.py) — float16 vector memmap + sqlite metadata, FAISS-backed search.
- [embed.py](embed.py) / [embed_english.py](embed_english.py) — index build (one-shot).
- [faiss_index.py](faiss_index.py) — builds the IVF-PQ index.
- [bm25.py](bm25.py) — builds & queries the FTS5 BM25 index.
- [hybrid.py](hybrid.py) — RRF fusion of semantic + BM25.
- [filters.py](filters.py) — post-retrieval metadata filtering.
- [context.py](context.py) — neighbor-segment lookup for display.
- [rerank.py](rerank.py) — batched LLM reranker + HyDE counter-claim generator.
- [search.py](search.py) — the CLI.

## Usage

```bash
# hybrid search (default, ~15s incl. model load)
./.venv/bin/python rag/search.py "divine mercy in creation"

# Hebrew queries
./.venv/bin/python rag/search.py "ואהבת לרעך כמוך"

# LLM-reranked top hits
./.venv/bin/python rag/search.py --rerank "love your neighbor"

# idea mode: finds supporting AND contradicting sources
./.venv/bin/python rag/search.py --idea "suffering is punishment for sin"

# filters
./.venv/bin/python rag/search.py "creation" --category Tanakh
./.venv/bin/python rag/search.py "repentance" --category Chasidut --not-category Modern
./.venv/bin/python rag/search.py "shabbos" --book Shabbat
./.venv/bin/python rag/search.py "love" --language he

# context expansion (show +/- N surrounding segments)
./.venv/bin/python rag/search.py "love your neighbor" --context 1

# semantic-only (skip BM25 fusion)
./.venv/bin/python rag/search.py "mystical creation" --no-hybrid
```

## Data on disk (~5.8 GB)

| File | Size | Purpose |
|---|---|---|
| `rag-data/meta.sqlite` | 2.2 GB | Per-segment metadata (book, ref, HE text, EN text) |
| `rag-data/bm25.sqlite` | 2.5 GB | FTS5 lexical index over normalized HE + EN |
| `rag-data/vectors.npy` | 1.0 GB | 2.05M × 256 float16 memmap |
| `rag-data/faiss.ivfpq` | 80 MB | IVF-PQ index for fast semantic search |

## Performance

- **Model cold-start**: ~8s (one-time per process; loads Model2Vec weights).
- **Semantic search**: ~5ms with FAISS (down from 12s brute force).
- **BM25 search**: ~20ms.
- **Hybrid retrieve (30 candidates)**: ~50ms + 8s cold start.
- **LLM rerank (50 candidates)**: ~35-50s per `claude -p` call.
- **Idea mode** (counter-claim gen + dual retrieve + rerank): ~90-120s total.

Rerank latency is dominated by `claude -p` session startup (hook/memory
loading), not model inference. Swap to the paid Anthropic API for <2s/call.

## Known limitations

- **Static embeddings**. Fast but semantically shallow vs. a real transformer;
  the hybrid + LLM rerank recovers most of the quality gap.
- **Partial cross-lingual alignment**. Mitigated by dual-indexing bilingual
  segments (one vector for HE side, one for EN).
- **Idea-mode contradiction discovery** depends on the HyDE counter-claim
  Claude generates. If the counter-claim is vague, contradicting retrieval
  suffers. Usually works well for concrete theological/halakhic claims.
- **Rate limits**. `claude -p` is metered against your Claude Pro/Max quota;
  heavy use will hit 5-hour and weekly caps.
