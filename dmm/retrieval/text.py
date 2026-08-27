"""Tokenisation for lexical retrieval over medical and PED terminology.

A general-purpose tokenizer is actively harmful here. Splitting on punctuation
turns ``IGF-1`` into ``igf`` and drops the ``1``; stripping digits loses ``T3``,
``17-AA``, ``5-alpha``, ``HDL-C``. Those exact strings are the highest-signal
query terms in this corpus, so the tokenizer keeps the compound form *and*
emits normalised variants, letting ``IGF1``, ``IGF-1``, and ``igf 1`` all match
one another.
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
_ALPHA_DIGIT = re.compile(r"[a-z]+|[0-9]+")

# Deliberately small. Aggressive stopword removal costs recall, and BM25's IDF
# already discounts terms that appear in most documents.
STOPWORDS = frozenset(
    """
    a an and are as at be been but by for from had has have he her him his i if in into is it its
    me my not of on or our so than that the their them then there these they this to too was we
    were what when which who will with would you your
    """.split()
)


def normalize_variants(token: str) -> list[str]:
    """Return the token plus the forms an equivalent query might use."""
    variants = [token]
    if "-" in token or "'" in token:
        parts = [part for part in re.split(r"[-']", token) if part]
        if len(parts) > 1:
            variants.extend(parts)
            variants.append("".join(parts))
    else:
        pieces = _ALPHA_DIGIT.findall(token)
        if len(pieces) > 1:
            # igf1 -> igf, 1 (so it also matches a document saying "IGF-1")
            variants.extend(pieces)
    return variants


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN.finditer(text.lower()):
        for variant in normalize_variants(match.group(0)):
            if variant and variant not in STOPWORDS:
                tokens.append(variant)
    return tokens


def token_groups(text: str) -> list[set[str]]:
    """One set of interchangeable variants per word in ``text``.

    Used for phrase-level entity matching. A document matches a term only when
    every word contributes at least one of its variants, which is what stops
    "sleepy-time" from matching any passage containing the word "time" and
    "borage-oil" from matching any passage containing "oil".

    Variants stay grouped rather than flattened because ``IGF-1`` indexes as
    {igf-1, igf, 1, igf1} while ``IGF1`` indexes as {igf1, igf, 1}; demanding
    every variant would miss the second spelling entirely.
    """
    groups: list[set[str]] = []
    for match in _TOKEN.finditer(text.lower()):
        variants = {variant for variant in normalize_variants(match.group(0)) if variant}
        if variants - STOPWORDS:
            groups.append(variants)
    return groups


def content_terms(text: str) -> set[str]:
    """Distinct meaningful terms, used for coverage digests and boosting."""
    return {token for token in tokenize(text) if len(token) > 2 or token.isdigit()}
