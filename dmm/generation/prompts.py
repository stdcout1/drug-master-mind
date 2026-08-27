"""Stable instructions shared by the generation stages.

These strings are the project's editorial policy. Retrieval decides what a
section may say; this decides how it reads.
"""

from __future__ import annotations

from typing import Sequence

from dmm.retrieval.hybrid_retriever import Evidence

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

Do not moralize about performance-enhancing drug use. Do not assume that improving a conventional \
health marker aligns with the reader's goals, or that the reader's goals are wrong.

Explain meaningful trade-offs, including where two things the reader wants pull against each other.

WHAT TO AVOID

Avoid filler. Do not write that something "should be monitored closely", that "careful \
consideration is required", that "patients should be monitored", or that "further research is \
needed" unless the evidence makes a specific point that those words are carrying. Explain the \
actual issue instead: what changes, why it matters, and what it would look like.

Do not repeat material that belongs to another section. Refer to that section by name instead.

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


def format_evidence(
    evidence: Sequence[Evidence], *, excerpt_chars: int, include_provenance: bool = False
) -> str:
    """Render evidence for a generation prompt.

    Timestamps and video identity are deliberately withheld from the writer: the
    public document does not cite speakers, and exposing IDs invites the model to
    write them into prose. Provenance is preserved in the dossier and debug
    artifacts instead.
    """
    if not evidence:
        return "(no evidence retrieved)"
    lines: list[str] = []
    for item in evidence:
        text = item.text
        if len(text) > excerpt_chars:
            text = text[: excerpt_chars - 1].rstrip() + "…"
        parts = [f"[{item.label}]"]
        category = item.payload.get("category")
        if item.kind == "fact" and category:
            parts.append(f"({category})")
        parts.append(text)
        qualifier = item.payload.get("qualifier")
        if qualifier:
            parts.append(f"— stated with the qualification: {qualifier}")
        if include_provenance:
            parts.append(
                f"[source {item.payload.get('video_id')} "
                f"{item.payload.get('timestamp_start')}-{item.payload.get('timestamp_end')}]"
            )
        lines.append(" ".join(parts))
    return "\n".join(lines)
