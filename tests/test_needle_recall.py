"""The test that motivates the redesign.

A single important fact is buried in a passage that is not a semantically obvious
match for a generic query about the drug: a throwaway remark about metformin and
IGF-1 in the middle of a video about something else, surrounded by transcripts
that talk about metformin's mechanism at length.

Naive RAG — one query, one embedding, top five chunks — misses it. Multi-query
planning plus hybrid retrieval must find it.
"""

from __future__ import annotations

from tests.conftest import ingest, open_retriever, write_transcript

NEEDLE = (
    "One thing worth flagging is that metformin appears to blunt IGF-1 signalling, "
    "which matters if you are running growth hormone at the same time."
)


DISTRACTOR_TOPICS = [
    "the liver where metformin suppresses glucose production during fasting",
    "mitochondrial complex one inhibition as the metformin mechanism",
    "hepatic gluconeogenesis and how metformin mechanism talk always returns to it",
    "the metformin mechanism debate about whether AMPK is even required",
    "intestinal absorption and the metformin mechanism in the gut lumen",
    "lactate handling and what the metformin mechanism implies for it",
    "glucagon opposition as another part of the metformin mechanism",
    "bile acid recycling and the proposed metformin mechanism there",
]


def build_corpus(workspace):
    """Eight distinct on-topic distractors plus one buried needle."""
    for index, topic in enumerate(DISTRACTOR_TOPICS):
        write_transcript(
            workspace / "transcripts",
            f"distractor{index}",
            "Metformin mechanism deep dive",
            [
                f"Today we go through {topic} in detail. " * 2,
                f"The metformin mechanism literature on {topic} is worth reading. " * 2,
                f"To summarise the metformin mechanism point about {topic}, it holds up. " * 2,
            ],
            drugs=["metformin"],
        )
    write_transcript(
        workspace / "transcripts",
        "buried",
        "Random Q and A about training and sleep",
        [
            "Today we are answering questions about sleep quality and training splits. " * 2,
            "Someone asked whether to train fasted, and honestly it depends on the person. " * 2,
            NEEDLE,
            "Anyway, back to the question about how many sets per muscle group per week. " * 2,
        ],
        drugs=["metformin", "growth hormone"],
    )


def contains_needle(run) -> bool:
    return any("IGF-1" in item.text for item in run.evidence)


def test_one_generic_query_over_dense_search_misses_the_needle(config, embedder, workspace):
    build_corpus(workspace)
    ingest(config, embedder)
    with open_retriever(config, embedder, use_lexical=False) as retriever:
        run = retriever.retrieve(["metformin mechanism"], limit=5)
    assert len(run.evidence) == 5
    assert not contains_needle(run), (
        "if the naive pattern already found this, the test corpus is not exercising the problem"
    )


def test_multi_query_hybrid_retrieval_finds_the_needle(config, embedder, workspace):
    build_corpus(workspace)
    ingest(config, embedder)
    # The kind of query set a retrieval planner produces for a mechanism section.
    plan = [
        "metformin mechanism of action",
        "metformin hepatic gluconeogenesis",
        "metformin mitochondrial complex",
        "metformin IGF-1",
        "metformin growth hormone",
        "metformin insulin sensitivity",
    ]
    with open_retriever(config, embedder) as retriever:
        run = retriever.retrieve(plan, aliases=["metformin"])
    assert contains_needle(run), "planned multi-query hybrid retrieval must surface the buried fact"


def test_the_lexical_channel_is_what_rescues_it(config, embedder, workspace):
    """Isolate the contribution: dense alone still misses it even with the plan."""
    build_corpus(workspace)
    ingest(config, embedder)
    plan = ["metformin mechanism of action", "metformin IGF-1", "metformin growth hormone"]

    with open_retriever(config, embedder, use_lexical=False) as retriever:
        dense_only = retriever.retrieve(plan, limit=8)
    with open_retriever(config, embedder) as retriever:
        hybrid = retriever.retrieve(plan, limit=8)

    assert not contains_needle(dense_only)
    assert contains_needle(hybrid)
    needle = next(item for item in hybrid.evidence if "IGF-1" in item.text)
    assert any("lexical" in channel for channel in needle.channels)


def test_dense_search_cannot_separate_igf_1_from_igf_2_but_lexical_can(config, embedder, workspace):
    write_transcript(
        workspace / "transcripts",
        "one",
        "Marker talk A",
        ["The speaker said the compound raises IGF-1 measurably over eight weeks. " * 2],
    )
    write_transcript(
        workspace / "transcripts",
        "two",
        "Marker talk A",
        ["The speaker said the compound raises IGF-2 measurably over eight weeks. " * 2],
    )
    ingest(config, embedder)

    with open_retriever(config, embedder, use_lexical=False) as retriever:
        dense = retriever.retrieve(["IGF-1"], limit=2)
    texts = [item.text for item in dense.evidence]
    assert len(set(texts)) == 2
    # The two passages are indistinguishable in vector space, so whichever one
    # dense search ranks first is an accident of tie-breaking, not relevance.
    assert embedder.embed_query(texts[0]) == embedder.embed_query(texts[1]), (
        "the stand-in embedder is meant to be blind to the digit, like real ones often are"
    )

    with open_retriever(config, embedder) as retriever:
        hybrid = retriever.retrieve(["IGF-1"], limit=2)
    assert "IGF-1" in hybrid.evidence[0].text, "lexical matching must break the tie correctly"


def test_the_needle_keeps_its_provenance(config, embedder, workspace):
    build_corpus(workspace)
    ingest(config, embedder)
    with open_retriever(config, embedder) as retriever:
        run = retriever.retrieve(["metformin IGF-1"], aliases=["metformin"])
    needle = next(item for item in run.evidence if "IGF-1" in item.text)
    provenance = needle.provenance()
    assert provenance["source_id"] == "buried"
    assert provenance["timestamp_start"]
    assert NEEDLE.split(",")[0] in provenance["source_text"]
