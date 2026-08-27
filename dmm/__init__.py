"""Local RAG pipeline for source-traceable PED drug reports.

The corpus of finalized transcripts under ``transcripts/`` is the authoritative
factual source for generated reports. ``PED.md`` supplies domain and audience
context only; it is never indexed as drug evidence.
"""

__all__ = ["config"]
