"""Build a book → English-translation-label lookup.

Sefaria's `English/merged.json` files carry a top-level `versions` list. A merged
file means Sefaria fused multiple translations at the verse level; we can't know
per-verse which one supplied the text (without parallel-reading every version),
but we can name the translations that went into the merge — and for unmerged
books, the exact version.

Output: rag-data/versions.json mapping book title → display string, e.g.
    "Genesis"  -> "THE JPS TANAKH: Gender-Sensitive Edition"
    "Shabbat"  -> "The William Davidson Edition - English · Sefaria Community Translation"
"""
from __future__ import annotations
import json
from pathlib import Path


DATA_ROOT = Path("/workspaces/sofer-safer/sefaria-data/json")
OUT_PATH = Path("/workspaces/sofer-safer/rag-data/versions.json")


def _versions_from_merged(d: dict) -> list[str]:
    """Pull a clean list of version titles from a merged.json top level."""
    raw = d.get("versions") or []
    titles: list[str] = []
    seen = set()
    for entry in raw:
        if isinstance(entry, list) and entry:
            t = entry[0]
        elif isinstance(entry, dict):
            t = entry.get("versionTitle") or entry.get("title")
        else:
            t = entry
        if not t or not isinstance(t, str):
            continue
        t = t.strip()
        if t and t not in seen:
            seen.add(t); titles.append(t)
    if not titles:
        vt = (d.get("versionTitle") or "").strip()
        if vt and vt.lower() != "merged":
            titles.append(vt)
    return titles


def build(root: Path = DATA_ROOT, out_path: Path = OUT_PATH) -> dict[str, str]:
    mapping: dict[str, str] = {}
    files = sorted(root.glob("**/English/merged.json"))
    print(f"scanning {len(files):,} English merged.json files ...", flush=True)
    for i, f in enumerate(files):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        title = d.get("title") or f.parent.parent.name
        titles = _versions_from_merged(d)
        if not titles:
            continue
        # One version → use it. Multiple → join with en-dot.
        mapping[title] = " · ".join(titles[:3]) + (" · …" if len(titles) > 3 else "")
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2))
    print(f"wrote {out_path}  ({len(mapping):,} books)")
    return mapping


def load(path: Path = OUT_PATH) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


if __name__ == "__main__":
    build()
