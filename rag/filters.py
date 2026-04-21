"""Metadata filters for retrieval post-processing.

We filter after semantic/hybrid retrieval rather than before, because the
vector store doesn't natively support filtered search. Retrieve a larger pool
and drop what doesn't match. If filters are very selective, increase the pool
via --pool or --over-retrieve.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Filters:
    include_categories: list[str] | None = None   # any-of match against meta['categories']
    exclude_categories: list[str] | None = None
    books: list[str] | None = None                # exact book name match
    language_required: str | None = None          # "he" or "en" — segment must have that text

    def is_empty(self) -> bool:
        return not (self.include_categories or self.exclude_categories
                    or self.books or self.language_required)

    def passes(self, meta: dict) -> bool:
        if self.books and meta.get("book") not in self.books:
            return False
        cats = meta.get("categories") or []
        cats_lower = [c.lower() for c in cats]
        if self.include_categories:
            want = [c.lower() for c in self.include_categories]
            if not any(w in cats_lower for w in want):
                return False
        if self.exclude_categories:
            block = [c.lower() for c in self.exclude_categories]
            if any(b in cats_lower for b in block):
                return False
        if self.language_required == "he" and not meta.get("he_text"):
            return False
        if self.language_required == "en" and not meta.get("en_text"):
            return False
        return True


def from_args(args) -> Filters:
    return Filters(
        include_categories=args.category or None,
        exclude_categories=args.not_category or None,
        books=args.book or None,
        language_required=args.language or None,
    )
