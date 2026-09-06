"""Section writing.

The writer's inputs are deliberately narrow: the outline for this section, the
evidence the organizer assigned to it, the titles of the other sections so it can
cross-reference instead of repeating, and the audience context. It does not see
the corpus, the retrieval plan, or the other sections' prose.

Its evidence arrives at two levels of salience. The organizer's grounded key
details come first, as a short explicit list of facts the section has committed
to. The full evidence block follows, still topped up to the configured limit
from everything retrieval found. The first is small and mandatory; the second is
broad and optional, and it stays broad because an organizer that can quietly
narrow it is an organizer that can hide the answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from dmm.config import SectionSpec
from dmm.generation.organizer import Outline
from dmm.generation.prompts import (
    ASSIGNED,
    DISPOSITION_ORDER,
    KEY_DETAIL_INSTRUCTIONS,
    PED_CONTEXT_GUARD,
    RESERVE,
    WRITER_INSTRUCTIONS,
    WRITER_SYSTEM,
    format_evidence,
    format_key_details,
)
from dmm.models.ollama_client import LocalLLM, ModelError
from dmm.retrieval.hybrid_retriever import Evidence

WRITER_PROMPT = """Write one section of a reference document about {drug}.

SECTION: {heading}

WHAT THIS SECTION IS FOR:
{objective}

STRUCTURE TO FOLLOW (write these subsections, in this order, using `###` headings):
{outline}

{key_details}{tensions}THE OTHER SECTIONS OF THIS DOCUMENT (do not write their content here; refer to them by name \
when a reader needs to be pointed there):
{other_sections}

{already_covered}{instructions}

FORMAT

Start directly with the first `###` subsection heading, or with prose if the structure above lists \
no subsections. Do not write the section's own `## {heading}` heading — it is added for you. Do not \
write a preamble, a summary line, a conclusion, or a list of references. Prose paragraphs, not \
bullet lists, unless the material is genuinely a list of discrete items. Do not include any \
bracketed evidence markers such as [E1] in your output.

EVIDENCE

Everything factual you write must come from the evidence below. Where the evidence is thin for a \
subsection, write less. Where it is absent, do not write the subsection at all.

Some items are shown with NEARBY CONTEXT BEFORE and NEARBY CONTEXT AFTER. That is the source text \
immediately around the retrieved passage, from the same document, and you may use it exactly as you \
would the passage itself.

{ped_guard}

READER CONTEXT:
{ped_context}

EVIDENCE:
{evidence}"""

# `dmm.generation.prompts._clip` is the only thing in the pipeline that appends
# this character, and it appends it to an excerpt it had to cut. So one of these
# in written prose is not a stylistic ellipsis: it is proof that a clipped
# excerpt was copied out of the evidence block rather than read. A masteron run
# ended four paragraphs mid-word on it, immediately before a heading.
CLIP_MARKER = "…"

TRANSCRIPTION_WARNING = """The section you wrote reproduced the evidence block instead of \
reporting from it. Write it again from the same material, in your own sentences.

The passages are source material, not a draft. Transcript passages in particular are speech: they \
carry filler words, false starts, mis-transcribed names and no sentence boundaries, and copying \
them puts all of that in a reference document. A passage that ends in … was cut to fit and its \
last sentence is incomplete — never carry that fragment across, and never weld it to the text that \
follows.

Keep the same facts, figures, units, hedging and attribution. Change the wording."""


def transcription_ratio(body: str, evidence_block: str, *, window: int = 12) -> float:
    """How much of the prose is a word-for-word run out of the evidence block.

    Twelve consecutive identical words is not a coincidence and not a quotation
    of a term of art; it is a sentence being carried across. Measured over 56
    sections on disk the median is 0.01 and healthy sections sit under 0.05,
    which is what a shared technical phrase costs. The failures are an order of
    magnitude clear of that: 0.81 and 0.65 on two `interactions` sections whose
    prose was visibly transcript, filler words included.
    """
    written = _shingles(body, window)
    if not written:
        return 0.0
    return len(written & _shingles(evidence_block, window)) / len(written)


AUDIENCE_LEAK_WARNING = """Your previous draft reproduced wording from the AUDIENCE CONTEXT document rather than from the evidence.

That document describes who the reader is and what they are trying to achieve. It is NOT evidence, it is not part of the corpus, and nothing in it can support a claim. Copying its sentences produces prose that looks sourced and is not.

Write the section again using only the numbered evidence. Where you want to say why something matters to this reader, say it in your own words and keep it to the point the evidence actually supports.
"""


def audience_overlap(body: str, ped_context: str) -> int:
    """The longest run of words the prose shares with the audience document.

    `PED.md` reaches every generation stage as context and is never indexed, so
    it cannot ground a claim -- but nothing stopped the writer reproducing it,
    and nothing could see that it had. `transcription_ratio` measures the body
    against the *evidence block*, and the audience document is not in it. Text
    copied from PED.md is therefore ungrounded by construction and invisible to
    every existing check.

    Measured over the first 36 reports of the 2026-09-06 regeneration: nine
    carried some overlap and `dhb` carried a 63-word contiguous run -- two whole
    PED.md paragraphs published as corpus-derived prose. The reports that merely
    brushed it shared nine or ten words, which is what a phrase like "blood
    pressure, lipids, glucose handling" costs any document on this subject.

    A run length rather than a ratio, because that is the shape of the failure:
    a section is not slightly PED.md-ish, it either lifts a passage or does not.
    Returns 0 when there is no audience document.
    """
    words = re.sub(r"\s+", " ", body or "").lower().split()
    ped = re.sub(r"\s+", " ", ped_context or "").lower().split()
    if not words or not ped:
        return 0
    # Longest common substring over word sequences, rolling one row at a time so
    # a long PED.md and a long section do not cost a full matrix.
    previous = [0] * (len(ped) + 1)
    longest = 0
    for word in words:
        current = [0] * (len(ped) + 1)
        for j, other in enumerate(ped, start=1):
            if word == other:
                current[j] = previous[j - 1] + 1
                if current[j] > longest:
                    longest = current[j]
        previous = current
    return longest


def _shingles(text: str, window: int) -> set[str]:
    words = re.sub(r"\s+", " ", text).split()
    if len(words) < window:
        return set()
    return {" ".join(words[index : index + window]) for index in range(len(words) - window + 1)}


_EVIDENCE_MARKER = re.compile(r"\s*\[E\d+(?:\s*,\s*E?\d+)*\]")
_META_LINE = re.compile(
    r"^\s*(here (is|are)\b|this section\b.*\b(covers|describes|will)\b|based on the (provided|given|supplied)\b"
    r"|the (evidence|passages?|transcripts?|sources?|corpus|material) (provided|given|above|below|shows|suggests that the)\b"
    r"|note:|okay[,.]|sure[,.])",
    re.IGNORECASE,
)


@dataclass
class WrittenSection:
    section_id: str
    heading: str
    markdown: str
    subsection_titles: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    model: str = ""
    word_count: int = 0
    problem: str | None = None
    # How much of this prose came across word for word, and whether a second
    # attempt was spent bringing it down. Recorded even when nothing was wrong,
    # so a healthy run says so rather than staying silent.
    verbatim_ratio: float = 0.0
    clipped_spans: int = 0
    transcription_repaired: bool = False
    # Longest run of words this section shares with the audience document. Zero
    # is the expected value; anything at the threshold means PED.md text reached
    # the prose, which is ungrounded by construction.
    audience_overlap_words: int = 0
    # What the writer was actually handed, in the order it was handed. Kept so a
    # missing fact can be traced to the stage that lost it without re-running.
    evidence: list[Evidence] = field(default_factory=list, repr=False)
    dispositions: dict[str, str] = field(default_factory=dict, repr=False)
    evidence_block: str = field(default="", repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "heading": self.heading,
            "model": self.model,
            "word_count": self.word_count,
            "subsection_titles": self.subsection_titles,
            "evidence_ids": self.evidence_ids,
            "problem": self.problem,
            "verbatim_ratio": round(self.verbatim_ratio, 3),
            "clipped_spans": self.clipped_spans,
            "transcription_repaired": self.transcription_repaired,
            "audience_overlap_words": self.audience_overlap_words,
        }


def clean_section_markdown(text: str, heading: str, *, strip_markers: bool) -> str:
    """Remove scaffolding a local model adds despite instructions."""
    lines = text.replace("\r\n", "\n").split("\n")
    cleaned: list[str] = []
    started = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            continue
        # Drop a repeated section heading or any level-1/2 heading the model
        # invents; only `###` and deeper belong inside a section body.
        if re.match(r"^#{1,2}\s", stripped):
            if stripped.lstrip("#").strip().lower() == heading.lower():
                continue
            line = "###" + stripped.lstrip("#")
            stripped = line.strip()
        if not started:
            if not stripped or _META_LINE.match(stripped):
                continue
            started = True
        cleaned.append(line.rstrip())

    body = "\n".join(cleaned).strip()
    if strip_markers:
        body = _EVIDENCE_MARKER.sub("", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def select_writer_evidence(
    evidence: Sequence[Evidence], outline: Outline, *, limit: int, backfill: Sequence[str]
) -> tuple[list[Evidence], dict[str, str]]:
    """The writer's evidence, assigned material first, then backfill by disposition.

    The organizer decides structure, not what the section is allowed to know.
    Left as a gatekeeper it starves the writer -- one trenbolone run handed the
    pharmacokinetics section 10 of 45 items, having excluded the chunk that
    carried the active-life figure, and then recorded in its own coverage note
    that no such figure was available. So its dispositions set the order and the
    label the writer sees, not the membership: `reserve` comes back first,
    `irrelevant` last, and both come back.
    """
    by_label = {item.label: item for item in evidence}
    assigned = set(outline.used_evidence_ids())
    # Assignment wins over whatever the organizer filed an item under, and an
    # item it never mentioned is held in reserve rather than treated as rejected.
    dispositions = {
        item.label: (
            ASSIGNED
            if item.label in assigned
            else outline.evidence_dispositions.get(item.label, RESERVE)
        )
        for item in evidence
    }

    selected_labels = outline.used_evidence_ids() or [item.label for item in evidence]
    selected = [by_label[label] for label in selected_labels if label in by_label][:limit]
    placed = {item.label for item in selected}

    eligible = [name for name in DISPOSITION_ORDER if name in set(backfill)]
    for disposition in eligible:
        for item in evidence:
            if len(selected) >= limit:
                break
            if item.label in placed or dispositions.get(item.label) != disposition:
                continue
            selected.append(item)
            placed.add(item.label)
    return selected, {item.label: dispositions[item.label] for item in selected}


class SectionWriter:
    def __init__(self, llm: LocalLLM, config) -> None:
        self.llm = llm
        self.config = config
        self.model = str(config.get("generation.writer_model"))

    @property
    def seed(self) -> int | None:
        value = self.config.get("generation.writer_seed")
        return None if value is None else int(value)

    def write(
        self,
        *,
        drug: str,
        section: SectionSpec,
        outline: Outline,
        evidence: Sequence[Evidence],
        other_sections: Sequence[str],
        already_covered: Sequence[str],
        ped_context: str,
    ) -> WrittenSection:
        limit = int(self.config.get("generation.writer_evidence_limit", 45))
        backfill = (
            list(self.config.get("generation.backfill_dispositions") or DISPOSITION_ORDER)
            if self.config.get("generation.writer_backfill", True)
            else []
        )
        selected, dispositions = select_writer_evidence(
            evidence, outline, limit=limit, backfill=backfill
        )

        if not selected:
            return WrittenSection(
                section_id=section.id,
                heading=section.heading,
                markdown="",
                model=self.model,
                problem="no evidence available for this section",
            )

        outline_text = "\n".join(
            f"### {subsection.title}\n    {subsection.focus}".rstrip()
            for subsection in outline.subsections
            if subsection.title
        ) or "(no subsections; write continuous prose covering the objective)"

        planned = outline.planned_details()
        key_details = ""
        if planned:
            key_details = KEY_DETAIL_INSTRUCTIONS + "\n\n" + format_key_details(planned) + "\n\n"

        tensions = ""
        if outline.tensions:
            tensions = (
                "TRADE-OFFS AND DISAGREEMENTS TO EXPLAIN RATHER THAN SMOOTH OVER:\n"
                + "\n".join(f"- {item}" for item in outline.tensions)
                + "\n\n"
            )

        covered = ""
        if already_covered:
            covered = (
                "ALREADY COVERED EARLIER IN THIS DOCUMENT (do not restate; point to it instead):\n"
                + "\n".join(f"- {item}" for item in already_covered)
                + "\n\n"
            )

        evidence_block = format_evidence(
            selected,
            excerpt_chars=int(self.config.get("generation.evidence_excerpt_chars", 900)),
            dispositions=dispositions,
            context_chars=int(self.config.get("generation.hydration.writer_context_chars", 400)),
            context_budget=int(
                self.config.get("generation.hydration.writer_context_budget", 16000)
            ),
        )
        prompt = WRITER_PROMPT.format(
            drug=drug,
            heading=section.heading,
            objective=section.objective,
            outline=outline_text,
            key_details=key_details,
            tensions=tensions,
            other_sections="\n".join(f"- {title}" for title in other_sections) or "(none)",
            already_covered=covered,
            instructions=WRITER_INSTRUCTIONS,
            ped_guard=PED_CONTEXT_GUARD,
            ped_context=ped_context,
            evidence=evidence_block,
        )

        strip_markers = not bool(self.config.get("report.inline_evidence_ids", False))
        try:
            raw = self.llm.complete(
                self.model,
                prompt,
                system=WRITER_SYSTEM,
                temperature=float(self.config.get("generation.writer_temperature", 0.0)),
                num_predict=int(self.config.get("generation.writer_num_predict", 2600)),
                seed=self.seed,
                role="writer",
            )
        except ModelError as exc:
            return WrittenSection(
                section_id=section.id,
                heading=section.heading,
                markdown="",
                model=self.model,
                evidence=list(selected),
                dispositions=dispositions,
                evidence_block=evidence_block,
                problem=f"writer failed: {exc}",
            )

        body = clean_section_markdown(raw, section.heading, strip_markers=strip_markers)
        ratio = transcription_ratio(body, evidence_block)
        clipped = body.count(CLIP_MARKER)
        repaired = False
        if body and self._needs_rewrite(ratio, clipped):
            rewritten, new_ratio, new_clipped = self._rewrite(
                prompt, section.heading, evidence_block, strip_markers=strip_markers
            )
            # Only keep the second attempt if it actually reads less like the
            # source. A rewrite that copies just as much has told us the
            # evidence is the problem, and the first answer at least had the
            # writer's full attention.
            if rewritten and (new_clipped, new_ratio) < (clipped, ratio):
                body, ratio, clipped, repaired = rewritten, new_ratio, new_clipped, True

        # The audience document is a separate leak with a separate cause, so it
        # gets its own measurement and its own retry rather than riding on the
        # transcription ratio -- which cannot see it at all, because PED.md is
        # not in the evidence block it compares against.
        lifted = audience_overlap(body, ped_context)
        if body and self._needs_audience_rewrite(lifted):
            rewritten = self._rewrite_without_audience(
                prompt, section.heading, strip_markers=strip_markers
            )
            after = audience_overlap(rewritten, ped_context) if rewritten else lifted
            # Same accept-only-if-better rule the transcription repair uses.
            if rewritten and after < lifted:
                body, lifted, repaired = rewritten, after, True
                ratio = transcription_ratio(body, evidence_block)
                clipped = body.count(CLIP_MARKER)

        titles = [line.lstrip("#").strip() for line in body.split("\n") if line.strip().startswith("###")]
        return WrittenSection(
            section_id=section.id,
            heading=section.heading,
            markdown=body,
            subsection_titles=titles,
            evidence_ids=[item.label for item in selected],
            model=self.model,
            word_count=len(body.split()),
            evidence=list(selected),
            dispositions=dispositions,
            evidence_block=evidence_block,
            problem=None if body else "writer returned an empty section",
            verbatim_ratio=ratio,
            clipped_spans=clipped,
            audience_overlap_words=lifted,
            transcription_repaired=repaired,
        )

    def _needs_audience_rewrite(self, longest: int) -> bool:
        """Whether this prose reproduces the audience document.

        A run length rather than a ratio: a section does not drift towards
        PED.md, it lifts a passage or it does not. Twelve words is the same
        window `transcription_ratio` treats as "not a coincidence", and it sits
        clear of what a shared technical phrase costs -- measured over the first
        36 reports of the 2026-09-06 run, the sections that merely brushed the
        document shared eight to ten words while `dhb` shared forty-five.
        """
        if not bool(self.config.get("generation.audience_overlap.repair", True)):
            return False
        limit = int(self.config.get("generation.audience_overlap.max_words", 12))
        return limit > 0 and longest >= limit

    def _rewrite_without_audience(
        self, prompt: str, heading: str, *, strip_markers: bool
    ) -> str:
        """One more attempt, with the failure named. Never raises."""
        try:
            raw = self.llm.complete(
                self.model,
                f"{AUDIENCE_LEAK_WARNING}\n\n{prompt}",
                system=WRITER_SYSTEM,
                temperature=float(self.config.get("generation.transcription.temperature", 0.4)),
                num_predict=int(self.config.get("generation.writer_num_predict", 2600)),
                seed=self.seed,
                role="audience_leak_repair",
            )
        except ModelError:
            return ""
        return clean_section_markdown(raw, heading, strip_markers=strip_markers)

    def _needs_rewrite(self, ratio: float, clipped: int) -> bool:
        """Whether this prose is close enough to its sources to be worth a retry.

        Two independent signals, because they catch different failures. A
        clipped excerpt carried across is certain -- nothing else writes that
        character -- and one is enough. The overlap ratio is a judgement call,
        and the default sits well above the healthy band so an ordinary section
        never pays for a second call: of the 56 sections measured when this was
        written, four cleared 0.30 and the worst healthy one was 0.05.
        """
        if not bool(self.config.get("generation.transcription.repair", True)):
            return False
        if clipped and bool(self.config.get("generation.transcription.repair_clipped", True)):
            return True
        limit = float(self.config.get("generation.transcription.max_verbatim_ratio", 0.30))
        return limit > 0 and ratio >= limit

    def _rewrite(
        self, prompt: str, heading: str, evidence_block: str, *, strip_markers: bool
    ) -> tuple[str, float, int]:
        """One more attempt, with the failure named. Never raises."""
        try:
            raw = self.llm.complete(
                self.model,
                f"{TRANSCRIPTION_WARNING}\n\n{prompt}",
                system=WRITER_SYSTEM,
                temperature=float(self.config.get("generation.transcription.temperature", 0.4)),
                num_predict=int(self.config.get("generation.writer_num_predict", 2600)),
                seed=self.seed,
                role="transcription_repair",
            )
        except ModelError:
            return "", 1.0, 0
        body = clean_section_markdown(raw, heading, strip_markers=strip_markers)
        return body, transcription_ratio(body, evidence_block), body.count(CLIP_MARKER)
