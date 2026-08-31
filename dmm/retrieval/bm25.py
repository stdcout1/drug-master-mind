"""Persistent BM25 index for the lexical half of hybrid retrieval.

Dense vectors are good at paraphrase and bad at exact identifiers. A passage
that says "IGF-1" once, in a video about something else, is precisely the kind
of result a nearest-neighbour search over an embedding of the whole passage will
rank far down and a term-matching index will surface immediately. Both channels
run for every query.
"""

from __future__ import annotations

import json
import math
import pickle
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from dmm.retrieval.text import token_groups, tokenize

INDEX_VERSION = 2
K1 = 1.5
B = 0.75


@dataclass
class LexicalHit:
    doc_id: str
    score: float
    rank: int


class BM25Index:
    """Okapi BM25 over an in-memory posting list, persisted with pickle."""

    def __init__(self) -> None:
        self.doc_ids: list[str] = []
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.average_length: float = 0.0
        self._position: dict[str, int] = {}

    # -- construction -----------------------------------------------------
    @classmethod
    def build(cls, documents: Iterable[tuple[str, str]]) -> "BM25Index":
        index = cls()
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for doc_id, text in documents:
            if doc_id in index._position:
                # Identical text in two sources hashes to one content-addressed
                # ID and therefore to one vector-store point, so a second copy
                # here would split that document's score across two positions
                # and leave `contains` and `allowed` seeing only the later one.
                # Six chunks of the real corpus are duplicated this way.
                continue
            tokens = tokenize(text)
            position = len(index.doc_ids)
            index._position[doc_id] = position
            index.doc_ids.append(doc_id)
            index.doc_len.append(len(tokens))
            counts: dict[str, int] = defaultdict(int)
            for token in tokens:
                counts[token] += 1
            for token, frequency in counts.items():
                postings[token].append((position, frequency))
        index.postings = dict(postings)
        total = sum(index.doc_len)
        index.average_length = total / len(index.doc_len) if index.doc_len else 0.0
        return index

    def __len__(self) -> int:
        return len(self.doc_ids)

    @property
    def document_ids(self) -> list[str]:
        return list(self.doc_ids)

    def contains(self, doc_id: str) -> bool:
        return doc_id in self._position

    # -- querying ---------------------------------------------------------
    def search(self, query: str, top_k: int, *, allowed: set[str] | None = None) -> list[LexicalHit]:
        tokens = tokenize(query)
        if not tokens or not self.doc_ids:
            return []
        total_docs = len(self.doc_ids)
        scores: dict[int, float] = defaultdict(float)
        seen: set[str] = set()

        for token in tokens:
            if token in seen:
                # Repeating a term in the query should not double its weight.
                continue
            seen.add(token)
            entries = self.postings.get(token)
            if not entries:
                continue
            idf = math.log(1.0 + (total_docs - len(entries) + 0.5) / (len(entries) + 0.5))
            for position, frequency in entries:
                length_norm = 1.0 - B + B * (self.doc_len[position] / (self.average_length or 1.0))
                scores[position] += idf * (frequency * (K1 + 1.0)) / (frequency + K1 * length_norm)

        if allowed is not None:
            allowed_positions = {self._position[doc] for doc in allowed if doc in self._position}
            scores = {position: score for position, score in scores.items() if position in allowed_positions}

        ordered = sorted(scores.items(), key=lambda item: (-item[1], self.doc_ids[item[0]]))[:top_k]
        return [
            LexicalHit(doc_id=self.doc_ids[position], score=score, rank=rank)
            for rank, (position, score) in enumerate(ordered)
        ]

    def documents_containing(self, terms: Sequence[str], limit: int) -> list[str]:
        """Documents containing a whole term, ordered by how many terms matched.

        This is the entity/tag channel: a direct lookup that does not compete
        with BM25's length normalisation.

        Matching is phrase-level — every word of a term must be present. An
        earlier version OR-ed the individual tokens, which made "sleepy-time"
        match any passage containing "time" and "borage-oil" match any passage
        containing "oil". Measured against the real corpus that returned the
        full requested limit of false hits for most multi-word compounds.
        """
        counts: dict[int, int] = defaultdict(int)
        for term in terms:
            positions: set[int] | None = None
            for variants in token_groups(term):
                matched: set[int] = set()
                for variant in variants:
                    matched.update(position for position, _ in self.postings.get(variant, []))
                if not matched:
                    positions = None
                    break
                positions = matched if positions is None else positions & matched
                if not positions:
                    break
            for position in positions or ():
                counts[position] += 1
        ordered = sorted(counts.items(), key=lambda item: (-item[1], self.doc_ids[item[0]]))[:limit]
        return [self.doc_ids[position] for position, _ in ordered]

    # -- persistence ------------------------------------------------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        with temp.open("wb") as handle:
            pickle.dump(
                {
                    "version": INDEX_VERSION,
                    "doc_ids": self.doc_ids,
                    "doc_len": self.doc_len,
                    "postings": self.postings,
                    "average_length": self.average_length,
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        temp.replace(path)
        path.with_suffix(".meta.json").write_text(
            json.dumps({"version": INDEX_VERSION, "documents": len(self.doc_ids)}, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "BM25Index | None":
        if not path.is_file():
            return None
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("version") != INDEX_VERSION:
            return None
        index = cls()
        index.doc_ids = payload["doc_ids"]
        index.doc_len = payload["doc_len"]
        index.postings = payload["postings"]
        index.average_length = payload["average_length"]
        index._position = {doc_id: i for i, doc_id in enumerate(index.doc_ids)}
        return index
