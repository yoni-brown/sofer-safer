"""LLM re-ranker for the Sefaria RAG.

Given a user idea and ~50 candidate passages (already retrieved semantically),
ask Claude to score each passage for support vs. contradiction in one call.
Uses the `claude` CLI with the user's OAuth session — no API key needed.

One batched call > 50 tiny calls: startup overhead per `claude -p` invocation
is ~10s; batching keeps total latency comparable to a single call.
"""
from __future__ import annotations
import json
import re
import subprocess
from typing import Optional


SYSTEM_PROMPT = """You rate Sefaria passages against a user's stated idea.

For each numbered passage, return a JSON object with keys:
  id: the passage number (integer, as given)
  support: 0-10, how strongly the passage AFFIRMS or argues FOR the idea
  contradict: 0-10, how strongly the passage DENIES or argues AGAINST the idea
  note: one short phrase (≤ 12 words) explaining the rating

Rules:
- support and contradict are independent: a passage can be 0/0 (irrelevant),
  8/0 (strong support), 0/7 (strong contradiction), or occasionally mixed.
- Tangential / "mentions related words but doesn't address the claim" = low scores.
- Use the Hebrew source if present; the English is a translation for reference.
- Output ONLY a JSON array, no prose, no code fence."""


USER_TEMPLATE = """Idea: {idea}

Passages to rate:

{passages_block}

Return a JSON array of {n} objects (one per passage, in order)."""


def _format_passage(i: int, p: dict, max_chars: int = 600) -> str:
    he = (p.get("he_text") or "").strip()
    en = (p.get("en_text") or "").strip()
    if len(he) > max_chars:
        he = he[:max_chars] + "…"
    if len(en) > max_chars:
        en = en[:max_chars] + "…"
    parts = [f"[{i}] {p.get('ref', '?')}"]
    if he:
        parts.append(f"  HE: {he}")
    if en:
        parts.append(f"  EN: {en}")
    return "\n".join(parts)


def _strip_fence(s: str) -> str:
    s = s.strip()
    # remove ```json ... ``` or ``` ... ```
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.DOTALL)
    return m.group(1).strip() if m else s


def rerank(
    idea: str,
    candidates: list[dict],
    *,
    model: str = "claude-haiku-4-5",
    timeout_s: int = 300,
    max_chars: int = 500,
) -> list[dict]:
    """Return `candidates` with added `support`, `contradict`, and `note` fields,
    reordered by max(support, contradict) desc. On failure, returns the input
    unchanged with `support=contradict=None`.
    """
    if not candidates:
        return []
    passages_block = "\n\n".join(_format_passage(i, p, max_chars) for i, p in enumerate(candidates))
    user_prompt = USER_TEMPLATE.format(idea=idea, n=len(candidates), passages_block=passages_block)

    try:
        proc = subprocess.run(
            [
                "claude", "-p",
                "--model", model,
                "--system-prompt", SYSTEM_PROMPT,
                user_prompt,
            ],
            capture_output=True, text=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        print(f"[rerank] timed out after {timeout_s}s; returning unranked.")
        return candidates
    if proc.returncode != 0:
        print(f"[rerank] claude exited {proc.returncode}: {proc.stderr[:400]}")
        return candidates

    raw = _strip_fence(proc.stdout)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"[rerank] JSON parse failed: {e}; raw head: {raw[:200]!r}")
        return candidates

    by_id = {int(d["id"]): d for d in data if "id" in d}
    for i, c in enumerate(candidates):
        scored = by_id.get(i)
        if scored is None:
            c["support"] = c["contradict"] = None
            c["note"] = None
        else:
            c["support"] = float(scored.get("support", 0) or 0)
            c["contradict"] = float(scored.get("contradict", 0) or 0)
            c["note"] = scored.get("note")

    # Sort: rated items (by max of the two scores) first, unrated at the end
    def sort_key(c):
        s = c.get("support")
        o = c.get("contradict")
        if s is None:
            return (-1, 0)
        return (1, max(s, o))
    candidates.sort(key=sort_key, reverse=True)
    return candidates


def generate_counter_claim(idea: str, *, model: str = "claude-haiku-4-5", timeout_s: int = 90) -> str | None:
    """Ask Claude to write a Jewish-text-style sentence that argues AGAINST
    the idea. Used as an additional retrieval anchor so contradictory sources
    surface even when the phrasing doesn't overlap with the literal claim.
    Returns None on failure; caller can fall back to a template.
    """
    system = ("You generate a single short passage (one sentence, ≤ 30 words) that "
              "argues directly AGAINST the user's claim, in the rhetorical style of "
              "a classical Jewish source (Tanakh/Talmud/commentary). No preamble, no "
              "quotes, no citations — just the sentence itself.")
    user = f"Claim to argue against: {idea}"
    try:
        proc = subprocess.run(
            ["claude", "-p", "--model", model, "--system-prompt", system, user],
            capture_output=True, text=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0:
        return None
    out = proc.stdout.strip()
    # Strip leading/trailing quotes or code fences if Claude added any
    out = _strip_fence(out).strip('"').strip()
    return out or None


def split_stance(ranked: list[dict], k: int = 10, min_score: float = 2.0) -> tuple[list[dict], list[dict]]:
    """Split reranked list into (supporting, contradicting) using the higher
    axis per passage; require min_score on the dominant axis."""
    supporting, contradicting = [], []
    for c in ranked:
        s = c.get("support") or 0
        o = c.get("contradict") or 0
        if s >= o and s >= min_score:
            supporting.append(c)
        elif o > s and o >= min_score:
            contradicting.append(c)
    return supporting[:k], contradicting[:k]
