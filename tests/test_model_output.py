"""Reading JSON back from a small local model.

Structured output is grammar-constrained, so it is well formed right up to the
point where the response hits ``num_predict`` and stops mid-token. That became a
real failure once the outline started carrying grounded details with verbatim
spans: the object doubled in size, and a cut-off outline decoded not as an error
but as its own first subsection -- an object with no ``subsections`` key, which
every consumer downstream reads as "the organizer produced nothing".

The result was a whole section written as one untitled block, from a response
that was almost entirely usable.
"""

from __future__ import annotations

from collections import defaultdict

from dmm.models.ollama_client import (
    _answers,
    extract_json_object,
    salvage_json_object,
)

OUTLINE_REQUIRED = {"required": ["subsections"]}

# A response cut off partway through its second subsection.
TRUNCATED = (
    '{"subsections": [{"title": "Half-Life", "focus": "how long", "evidence_ids": ["E4"]}, '
    '{"title": "Detection Wind'
)


def test_a_complete_object_is_read_strictly():
    assert extract_json_object('{"subsections": [], "tensions": []}') == {
        "subsections": [],
        "tensions": [],
    }


def test_json_wrapped_in_prose_or_a_fence_still_reads():
    fenced = '```json\n{"gaps": [], "additional_queries": ["one"]}\n```'
    assert extract_json_object(fenced) == {"gaps": [], "additional_queries": ["one"]}
    assert extract_json_object('Sure! {"gaps": []} hope that helps') == {"gaps": []}


def test_scanning_inward_finds_a_fragment_of_a_truncated_object():
    """The bug, pinned so the fix cannot quietly regress.

    Without salvage the scan walks past the outer object it could not decode and
    returns the first subsection instead, which is a dict and therefore looks
    like a valid answer.
    """
    fragment = extract_json_object(TRUNCATED)
    assert fragment == {"title": "Half-Life", "focus": "how long", "evidence_ids": ["E4"]}
    assert not _answers(fragment, OUTLINE_REQUIRED)


def test_a_truncated_object_is_repaired_rather_than_mistaken_for_a_fragment():
    repaired = extract_json_object(TRUNCATED, salvage=True)
    assert _answers(repaired, OUTLINE_REQUIRED)
    assert repaired["subsections"][0]["title"] == "Half-Life"
    # The unfinished tail is dropped, which costs one subsection rather than the
    # outline. Every evidence ID the first subsection claimed survives, and the
    # rest of the evidence reaches the writer through backfill regardless.
    assert len(repaired["subsections"]) == 1


def test_salvage_leaves_a_complete_object_alone():
    assert salvage_json_object('{"subsections": [1, 2]}') is None


def test_salvage_declines_when_there_is_nothing_to_recover():
    assert salvage_json_object("not json at all") is None
    assert salvage_json_object('{"subsections') is None
    assert extract_json_object("no object here", salvage=True) is None


def test_salvage_cuts_before_an_unfinished_element_not_after_it():
    cut = '{"queries": ["one", "two", "thr'
    assert salvage_json_object(cut) == {"queries": ["one", "two"]}


def test_salvage_is_not_confused_by_braces_inside_strings():
    cut = '{"note": "a { brace and a ] bracket", "items": [1, 2'
    assert salvage_json_object(cut) == {"note": "a { brace and a ] bracket", "items": [1]}


def test_a_schema_with_no_required_keys_accepts_anything():
    assert _answers({"anything": 1}, {})


def test_any_required_key_is_enough():
    """Lenient on purpose: a model that answers one of two keys has answered."""
    schema = {"required": ["gaps", "additional_queries"]}
    assert _answers({"gaps": []}, schema)
    assert not _answers({"title": "a fragment"}, schema)


# -- retrying a response that decoded but answered the wrong question ---------
class FakeChat:
    """A LocalLLM whose transport is scripted, so retries can be counted."""

    def __init__(self, responses):
        from dmm.models.ollama_client import LocalLLM

        self.responses = list(responses)
        self.calls = 0
        self.attempts = 3
        self.context_window = 4096
        self.call_count = 0
        self.salvaged_json_count = 0
        # The real accounting, not a stub of it: these tests are about how many
        # attempts a response costs, which is exactly what `_record` reports.
        self.retry_count = 0
        self.seconds_by_role = defaultdict(float)
        self.calls_by_role = defaultdict(int)
        self.retries_by_role = defaultdict(int)
        self._record = LocalLLM._record.__get__(self, FakeChat)

    def _chat(self, model, prompt, *, system, options, response_format):
        self.calls += 1
        return self.responses[min(self.calls - 1, len(self.responses) - 1)]


def structured(responses, schema, **kwargs):
    from dmm.models.ollama_client import LocalLLM

    llm = FakeChat(responses)
    return LocalLLM.structured(llm, "m", "prompt", schema, **kwargs), llm


def test_an_object_that_does_not_answer_the_schema_is_retried():
    """`_answers` was decorative: the early return fired before any retry could.

    A dosing pass asked for `{"reported_dosing": [...]}` answered with a single
    bare dose object. That decoded, so it was accepted on the first attempt and
    the whole pass silently produced nothing -- which is exactly the failure
    `_answers` exists to catch.
    """
    wrong = '{"context": "performance_use_report", "dose": {"value": 50, "unit": "mg"}}'
    right = '{"reported_dosing": [{"context": "community_report"}]}'
    result, llm = structured([wrong, right], {"required": ["reported_dosing"]})
    assert llm.calls == 2, "the first response should not have ended the attempt loop"
    assert result == {"reported_dosing": [{"context": "community_report"}]}


def test_a_non_answering_object_is_still_better_than_nothing():
    """Once the retries are spent it is returned rather than discarded.

    It is a real extraction with the wrong envelope; the caller can often read
    it. Throwing it away to hold a principle costs the pass either way.
    """
    wrong = '{"context": "performance_use_report", "dose": {"value": 50, "unit": "mg"}}'
    result, llm = structured([wrong], {"required": ["reported_dosing"]}, default={})
    assert llm.calls == 3, "every attempt is spent before settling"
    assert result["context"] == "performance_use_report"


def test_an_answering_response_costs_exactly_one_call():
    right = '{"reported_dosing": []}'
    result, llm = structured([right], {"required": ["reported_dosing"]})
    assert llm.calls == 1
    assert result == {"reported_dosing": []}
