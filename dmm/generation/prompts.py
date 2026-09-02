"""Stable instructions shared by the generation stages.

These strings are the project's editorial policy. Retrieval decides what a
section may say; this decides how it reads.

``format_evidence`` is also where post-selection hydration happens. A chunk is
indexed small because small chunks rank well, and the neighbouring source text
stored beside it (``chunking.context_chars``) was, until now, carried through
every stage and shown to nobody. That cost a real fact: the passage carrying
trenbolone's hexahydrobenzocarbonate half-life sits directly beside the acetate
and enanthate half-lives, in a subsection about half-lives across esters, and
only the retrieved sentence was ever rendered. Rendering the stored context
beside the passage costs no re-indexing and no second retrieval, because the
text is already on the point.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from dmm.generation.grounding import KeyDetail, context_after, context_before, merged_context
from dmm.retrieval.hybrid_retriever import Evidence

# What the organizer decided about one evidence item. The distinction that
# matters is between "not assigned" and "not useful": collapsing them into one
# `excluded` list is what made the organizer's advice unreadable, since the
# pipeline then had to hand back everything it rejected anyway.
ASSIGNED = "assigned"
RESERVE = "reserve"
BELONGS_ELSEWHERE = "belongs_elsewhere"
IRRELEVANT = "irrelevant"

# Order a writer's evidence is filled in. Assigned material leads; genuinely
# off-topic material still arrives, last, because an organizer that wrongly
# rejects a passage must not be able to hide it.
DISPOSITION_ORDER: tuple[str, ...] = (ASSIGNED, RESERVE, BELONGS_ELSEWHERE, IRRELEVANT)

_DISPOSITION_TAG = {
    ASSIGNED: "ASSIGNED",
    RESERVE: "SUPPORTING",
    BELONGS_ELSEWHERE: "ANOTHER SECTION'S MATERIAL",
    IRRELEVANT: "LOW PRIORITY",
}

_DISPOSITION_LEGEND = """ASSIGNED is the material the structure above was built from. SUPPORTING is relevant \
material the structure did not need; use it where it helps. ANOTHER SECTION'S MATERIAL belongs to a \
different section of this document — draw on it only if it directly supports a subsection here, and \
do not build a subsection out of it. LOW PRIORITY was judged off-topic; it is here so that judgement \
can be wrong, not because it needs using."""

# Given to every stage that sees PED.md. The distinction it draws is the single
# most important guard in the pipeline: domain context expands what gets
# searched for, and never substitutes for what the corpus actually said.
PED_CONTEXT_GUARD = """The document below describes what this audience wants and worries about. It is \
audience context, not evidence.

You may use it to decide what is worth explaining and why a finding matters to this reader. You may \
NOT use it as a source of facts about any substance. "Readers on GH want high IGF-1" is context; \
"this substance lowers IGF-1" is a factual claim that must come from the retrieved evidence or not \
be written at all."""

WRITER_SYSTEM = (
    "You are a technical author writing reference material about drugs, hormones, "
    "and performance-enhancing substances for a knowledgeable, non-clinician "
    "readership. You explain how things work and why that matters. You write only "
    "what your source material supports."
)

# The permanent writer contract.
WRITER_INSTRUCTIONS = """HOW TO WRITE

Write for a technically curious reader who wants to understand what the substance actually does and \
why it matters in a performance or physique context.

Be explanatory rather than encyclopedic. Connect mechanisms to practical significance: when you \
describe a molecular pathway, say why that pathway could matter for performance, hypertrophy, \
recovery, body composition, bloodwork, or an adverse effect — but only when the evidence supports \
that connection. Where it does not, describe the mechanism and stop.

Prefer concrete explanation to generic clinical language. Use technical terminology where it earns \
its place, and explain an unfamiliar mechanism the first time it appears.

Where the evidence carries a specific figure — a value, a range, a unit, a ratio, a duration — write \
the figure rather than a description of it. "A half-life of about eight days" says something; "a \
long half-life" says almost nothing, and the reader cannot recover the first from the second.

Do not moralize about performance-enhancing drug use. Do not assume that improving a conventional \
health marker aligns with the reader's goals, or that the reader's goals are wrong.

Explain meaningful trade-offs, including where two things the reader wants pull against each other.

WHAT TO AVOID

Avoid filler. Do not write that something "should be monitored closely", that "careful \
consideration is required", that "patients should be monitored", or that "further research is \
needed" unless the evidence makes a specific point that those words are carrying. Explain the \
actual issue instead: what changes, why it matters, and what it would look like.

Do not repeat material that belongs to another section. Refer to that section by name instead.

Report from the evidence; do not reproduce it. The passages are source material, not a draft to \
tidy up, and a sentence carried across word for word is the failure this is warning about. Most of \
them are speech: they carry filler words, false starts, mis-transcribed names and no sentence \
boundaries, and all of that arrives with the sentence. Where a passage ends in … it was cut to fit \
and its last sentence is unfinished — take the fact and leave the fragment, and never run it into \
the words that follow.

Keep every figure, unit, hedge and attribution exactly as the evidence has it. It is the wording \
that should be yours, not the facts.

Do not inflate thin evidence to fill a section. If the corpus says little about something, say \
what it says and move on. A short honest paragraph beats three padded ones.

Do not invent facts, numbers, doses, study results, or mechanisms that are not in the evidence \
given to you. Do not fill a gap with general knowledge about the drug class.

Preserve uncertainty and hedging that the source material carries. If the evidence says "some \
people report", do not write "users experience". If sources disagree, say so and describe the \
disagreement rather than picking a side.

Do not turn descriptive material into individualised instructions. Reporting that a dose range is \
discussed is fine; telling the reader what to take is not. Never convert pharmacokinetics into a \
schedule or a protocol.

Do not mention this process. No references to evidence, passages, retrieval, transcripts, sources, \
corpora, prompts, or what you were given. Write as though you simply know the subject."""

# Sits above the evidence block, not inside it. The failure this addresses is
# not that the writer lacked a figure — it had the figure, in one of forty-five
# equally weighted lines — but that nothing told it which of the several hundred
# numbers in that block the section would be wrong without.
KEY_DETAIL_INSTRUCTIONS = """FACTUAL DETAILS THIS SECTION MUST CONTAIN

Each of these was selected because losing it would damage the section. Work each one into the prose \
naturally — you choose the wording and the placement, not whether to include it.

Keep the specific value, range, unit, ratio, name, or distinction as given. "2-3 days" does not \
become "a short active life". Do not add precision the detail does not carry, do not turn a \
source-specific observation into a universal fact, and keep whatever hedging and attribution the \
detail carries.

The quoted text under each detail is the source wording it came from. It is there so you write the \
same fact, not so you quote it.

These are a floor, not a ceiling. Everything else in the evidence block remains available, and \
nothing there is required."""


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    if limit <= 0 or not text:
        return ""
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def format_key_details(planned: Sequence[tuple[str, Sequence[KeyDetail]]]) -> str:
    """Render the organizer's content commitments, grouped by subsection."""
    blocks: list[str] = []
    for title, details in planned:
        if not details:
            continue
        lines = [f"### {title}" if title else "### (this section)"]
        for detail in details:
            lines.append(f"- {detail.detail}")
            for span in detail.spans:
                lines.append(f'    source wording: "{span.text}"')
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def format_evidence(
    evidence: Sequence[Evidence],
    *,
    excerpt_chars: int,
    dispositions: Mapping[str, str] | None = None,
    context_chars: int = 0,
    context_budget: int = 0,
    include_provenance: bool = False,
) -> str:
    """Render evidence for a generation prompt.

    Timestamps and video identity are deliberately withheld from the writer: the
    public document does not cite speakers, and exposing IDs invites the model to
    write them into prose. Provenance is preserved in the dossier and debug
    artifacts instead.

    ``context_chars`` hydrates each chunk with the neighbouring source text
    already stored on its point. ``context_budget`` caps the total across the
    block and is spent in the order items arrive, so the assigned material at
    the front keeps its context and a long tail gives it up rather than the
    prompt overflowing. Facts are never hydrated: a fact is already one
    statement, and its stored context is the parent chunk's, not its own.
    """
    if not evidence:
        return "(no evidence retrieved)"
    remaining = context_budget if context_budget > 0 else None
    lines: list[str] = []
    if dispositions:
        lines.append(_DISPOSITION_LEGEND)
        lines.append("")
    for item in evidence:
        text = _clip(item.text, excerpt_chars)
        head = f"[{item.label}]"
        tag = _DISPOSITION_TAG.get(str((dispositions or {}).get(item.label, "")))
        if tag:
            head = f"{head} {tag}"
        category = item.payload.get("category")
        if item.kind == "fact" and category:
            head = f"{head} ({category})"
        qualifier = item.payload.get("qualifier")
        suffix = f" — stated with the qualification: {qualifier}" if qualifier else ""
        if include_provenance:
            suffix += f" [source {item.payload.get('locator') or item.source_id}]"

        before = after = joined = ""
        if context_chars > 0 and item.kind != "fact":
            allowance = context_chars if remaining is None else min(context_chars, remaining)
            before = _clip(context_before(item), allowance)
            allowance = context_chars if remaining is None else min(context_chars, remaining - len(before))
            after = _clip(context_after(item), allowance)
            if not before and not after:
                # An evidence record saved before the two halves were carried
                # separately still holds them merged. Replaying an old
                # `final_evidence.json` should not silently lose its context.
                joined = _clip(merged_context(item), allowance)
            if remaining is not None:
                remaining = max(0, remaining - len(before) - len(after) - len(joined))

        if not (before or after or joined):
            lines.append(f"{head} {text}{suffix}")
            continue
        block = [head]
        if before:
            block.append(f"  NEARBY CONTEXT BEFORE: {before}")
        block.append(f"  RETRIEVED PASSAGE: {text}{suffix}")
        if after:
            block.append(f"  NEARBY CONTEXT AFTER: {after}")
        if joined:
            block.append(f"  NEARBY CONTEXT: {joined}")
        lines.append("\n".join(block))
    return "\n".join(lines)


def hydration_summary(
    evidence: Sequence[Evidence], dispositions: Mapping[str, str] | None = None
) -> list[dict[str, Any]]:
    """What each item contributed to a rendered block, for the debug artifacts.

    Enough to answer "what did the writer actually see for E13" without storing
    a second copy of forty-five passages that ``final_evidence.json`` already
    holds in full.
    """
    return [
        {
            "evidence_id": item.label,
            "kind": item.kind,
            "doc_id": item.doc_id,
            "chunk_id": item.payload.get("chunk_id"),
            "source_id": item.source_id,
            "locator": item.payload.get("locator", ""),
            "disposition": (dispositions or {}).get(item.label, ""),
            "text_chars": len(item.text),
            "context_before_chars": len(context_before(item)),
            "context_after_chars": len(context_after(item)),
        }
        for item in evidence
    ]
