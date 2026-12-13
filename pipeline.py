#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from faster_whisper import BatchedInferencePipeline, WhisperModel
from ollama import chat, show
from pydantic import BaseModel, Field, ValidationError


AUDIO_EXTENSIONS = {
    ".aac", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav", ".webm",
}

DEFAULT_WHISPER_MODEL = "turbo"
DEFAULT_SUMMARY_MODEL = "qwen3.5:2b"

SUMMARY_SCHEMA_VERSION = 2
MAX_CONSECUTIVE_LLM_FAILURES = 5
LLM_ATTEMPTS = 4
OLLAMA_NUM_CTX = 32768
OLLAMA_NUM_PREDICT = 4096


class StructuredOutputError(RuntimeError):
    pass


class KeyPointRef(BaseModel):
    point: str = Field(
        description=(
            "A concise description of an important claim, observation, "
            "position, or recommendation made by the speaker."
        )
    )
    start_segment_id: str = Field(
        description="Exact segment ID where the discussion begins."
    )
    end_segment_id: str = Field(
        description="Exact segment ID where the discussion ends."
    )


class TopicSpanRef(BaseModel):
    topic: str = Field(
        description=(
            "Short normalized topic label such as blood pressure, "
            "hematocrit, lipids, fertility, kidney health, or injection practices."
        )
    )
    note: str = Field(
        description="One short description of what is discussed in this span."
    )
    start_segment_id: str = Field(
        description="Exact segment ID where this topic begins."
    )
    end_segment_id: str = Field(
        description="Exact segment ID where this topic ends."
    )


class ChunkSummary(BaseModel):
    overview: str = Field(
        description="A concise 1-3 sentence summary of this transcript chunk."
    )
    topics: list[str] = Field(
        description="Normalized harm-reduction topics meaningfully discussed."
    )
    drugs_mentioned: list[str] = Field(
        description=(
            "Generic names of drugs or pharmacologic agents receiving "
            "meaningful discussion."
        )
    )
    topic_spans: list[TopicSpanRef] = Field(max_length=5)
    key_points: list[KeyPointRef] = Field(max_length=5)


class FinalVideoSummary(BaseModel):
    executive_summary: str = Field(
        description=(
            "A concise 2-4 sentence technical overview of the video's main content."
        )
    )
    topics: list[str] = Field(
        description="Normalized major topics covered by the full video."
    )
    drugs_mentioned: list[str] = Field(
        description=(
            "Generic names of drugs or pharmacologic agents meaningfully "
            "discussed in the video."
        )
    )
    source_value: str = Field(
        description=(
            "One concise sentence explaining what research questions "
            "this video is particularly useful as a source for."
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download YouTube audio, transcribe it with faster-whisper, "
            "create a structured timestamped PED harm-reduction source index "
            "using a local Ollama model, then delete the audio."
        )
    )

    parser.add_argument(
        "url",
        help="YouTube video, playlist, channel, or channel /videos URL.",
    )
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument("--output-dir", type=Path, default=Path("transcripts"))

    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--compute-type",
        default=None,
        help="Defaults to float16 on CUDA and int8 on CPU.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--language",
        default=None,
        help='Example: --language en. Leave unset for automatic detection.',
    )

    parser.add_argument("--summary-model", default=DEFAULT_SUMMARY_MODEL)
    parser.add_argument(
        "--summary-chunk-chars",
        type=int,
        default=8000,
        help=(
            "Approximate amount of timestamped transcript text sent "
            "to the local model per chunk."
        ),
    )
    parser.add_argument(
        "--llm-attempts",
        type=int,
        default=LLM_ATTEMPTS,
        help="Structured-output attempts per LLM request.",
    )
    parser.add_argument(
        "--max-consecutive-llm-failures",
        type=int,
        default=MAX_CONSECUTIVE_LLM_FAILURES,
        help=(
            "Abort new work after this many videos consecutively fail "
            "their LLM summarization step."
        ),
    )

    parser.add_argument(
        "--queue-size",
        type=int,
        default=3,
        help="Maximum downloaded audio files waiting for processing.",
    )
    parser.add_argument("--concurrent-fragments", type=int, default=4)
    parser.add_argument("--sleep-min", type=float, default=5.0)
    parser.add_argument("--sleep-max", type=float, default=10.0)
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Do not delete audio after successful processing.",
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.queue_size < 1:
        parser.error("--queue-size must be >= 1")
    if args.summary_chunk_chars < 2000:
        parser.error("--summary-chunk-chars must be >= 2000")
    if args.llm_attempts < 1:
        parser.error("--llm-attempts must be >= 1")
    if args.max_consecutive_llm_failures < 1:
        parser.error("--max-consecutive-llm-failures must be >= 1")
    if args.sleep_min < 0 or args.sleep_max < 0:
        parser.error("sleep values must be >= 0")
    if args.sleep_max < args.sleep_min:
        parser.error("--sleep-max must be >= --sleep-min")

    return args


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    atomic_write_text(
        path,
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
    )


def final_json_path(output_dir: Path, video_id: str) -> Path:
    return output_dir / f"{video_id}.json"


def final_txt_path(output_dir: Path, video_id: str) -> Path:
    return output_dir / f"{video_id}.txt"


def raw_transcript_path(raw_dir: Path, video_id: str) -> Path:
    return raw_dir / f"{video_id}.json"


def summary_cache_path(cache_dir: Path, video_id: str) -> Path:
    return cache_dir / f"{video_id}.json"


def video_is_complete(output_dir: Path, video_id: str) -> bool:
    return (
        final_json_path(output_dir, video_id).exists()
        and final_txt_path(output_dir, video_id).exists()
    )


def find_audio_for_id(audio_dir: Path, video_id: str) -> Path | None:
    if not audio_dir.exists():
        return None

    for path in audio_dir.glob(f"{video_id}.*"):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            return path

    return None


def info_json_path(audio_path: Path) -> Path:
    return audio_path.with_suffix(".info.json")


def remove_audio(audio_path: Path) -> None:
    audio_path.unlink(missing_ok=True)
    info_json_path(audio_path).unlink(missing_ok=True)


def load_metadata(audio_path: Path, video_id: str) -> dict[str, Any]:
    path = info_json_path(audio_path)

    if not path.exists():
        return {
            "id": video_id,
            "title": None,
            "description": None,
            "channel": None,
            "channel_id": None,
            "uploader": None,
            "upload_date": None,
            "duration": None,
            "webpage_url": f"https://www.youtube.com/watch?v={video_id}",
        }

    try:
        with path.open("r", encoding="utf-8") as file:
            info = json.load(file)
    except Exception as exc:
        print(f"[metadata-warning] {path}: {exc}", file=sys.stderr)
        return {
            "id": video_id,
            "title": None,
            "description": None,
            "channel": None,
            "channel_id": None,
            "uploader": None,
            "upload_date": None,
            "duration": None,
            "webpage_url": f"https://www.youtube.com/watch?v={video_id}",
        }

    return {
        "id": info.get("id") or video_id,
        "title": info.get("title"),
        "description": info.get("description"),
        "channel": info.get("channel"),
        "channel_id": info.get("channel_id"),
        "uploader": info.get("uploader"),
        "upload_date": info.get("upload_date"),
        "duration": info.get("duration"),
        "webpage_url": (
            info.get("webpage_url")
            or f"https://www.youtube.com/watch?v={video_id}"
        ),
    }


def transcribe_audio(
    *,
    audio_path: Path,
    model: BatchedInferencePipeline,
    batch_size: int,
    language: str | None,
) -> tuple[list[dict[str, Any]], str, str, float]:
    kwargs: dict[str, Any] = {"batch_size": batch_size}

    if language:
        kwargs["language"] = language

    segments_iterator, info = model.transcribe(str(audio_path), **kwargs)

    segments: list[dict[str, Any]] = []
    text_parts: list[str] = []

    for index, segment in enumerate(segments_iterator):
        text = segment.text.strip()
        segment_id = f"S{index:06d}"

        segments.append(
            {
                "id": segment_id,
                "start": round(float(segment.start), 3),
                "end": round(float(segment.end), 3),
                "text": text,
            }
        )

        if text:
            text_parts.append(text)

    return (
        segments,
        " ".join(text_parts),
        info.language,
        float(info.language_probability),
    )


def format_segment_for_llm(segment: dict[str, Any]) -> str:
    return (
        f'{segment["id"]} '
        f'[{segment["start"]:.3f}-{segment["end"]:.3f}] '
        f'{segment["text"]}'
    )


def build_transcript_chunks(
    segments: list[dict[str, Any]],
    max_chars: int,
) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_chars = 0

    for segment in segments:
        formatted = format_segment_for_llm(segment)
        size = len(formatted) + 1

        if current and current_chars + size > max_chars:
            chunks.append(current)
            current = []
            current_chars = 0

        current.append(segment)
        current_chars += size

    if current:
        chunks.append(current)

    return chunks


def structured_chat(
    *,
    model: str,
    schema: type[BaseModel],
    prompt: str,
    attempts: int,
) -> BaseModel:
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        response = None
        num_predict = min(
            OLLAMA_NUM_PREDICT * attempt,
            OLLAMA_NUM_CTX,
        )

        try:
            response = chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                format=schema.model_json_schema(),
                think=False,
                options={
                    "temperature": 0,
                    "num_ctx": OLLAMA_NUM_CTX,
                    "num_predict": num_predict,
                },
            )

            content = response.message.content
            return schema.model_validate_json(content)

        except ValidationError as exc:
            last_error = exc
            print(
                f"[llm-retry] malformed structured output "
                f"(attempt {attempt}/{attempts}, "
                f"num_predict={num_predict})"
            )

            if response is not None:
                content = response.message.content or ""
                print(
                    "[llm-retry] response ended with: "
                    + repr(content[-250:])
                )

        except Exception as exc:
            last_error = exc
            print(
                f"[llm-retry] {type(exc).__name__}: {exc} "
                f"(attempt {attempt}/{attempts})"
            )

        if attempt < attempts:
            time.sleep(2 * attempt)

    raise StructuredOutputError(
        f"Local model {model!r} failed to produce valid "
        f"{schema.__name__} after {attempts} attempts"
    ) from last_error


def resolve_segment_range(
    *,
    start_segment_id: str,
    end_segment_id: str,
    chunk: list[dict[str, Any]],
) -> dict[str, Any] | None:
    positions = {
        segment["id"]: index
        for index, segment in enumerate(chunk)
    }

    if (
        start_segment_id not in positions
        or end_segment_id not in positions
    ):
        return None

    start_index = positions[start_segment_id]
    end_index = positions[end_segment_id]

    if start_index > end_index:
        start_index, end_index = end_index, start_index

    first = chunk[start_index]
    last = chunk[end_index]

    return {
        "start_segment_id": first["id"],
        "end_segment_id": last["id"],
        "start_seconds": first["start"],
        "end_seconds": last["end"],
    }


def summarize_chunk(
    *,
    model: str,
    chunk: list[dict[str, Any]],
    chunk_number: int,
    total_chunks: int,
    title: str,
    description: str,
    llm_attempts: int,
) -> ChunkSummary:
    transcript = "\n".join(
        format_segment_for_llm(segment)
        for segment in chunk
    )

    prompt = f"""
You are indexing a YouTube transcript about harm reduction related to
performance-enhancing drugs (PEDs).

This is a SOURCE INDEXING task.

Do not give medical advice.
Do not fact-check the speaker.
Do not convert the speaker's claims into established facts.

Your job is to make this transcript easy for a future research agent
to search and source.

This is chunk {chunk_number} of {total_chunks}.

Each transcript line starts with an EXACT segment ID followed by its
timestamp.

Example:

S000123 [415.200-420.900] transcript text

IMPORTANT:

For every topic span and key point, start_segment_id and end_segment_id
MUST be copied exactly from segment IDs visible in this transcript chunk.

Never invent a segment ID.

RULES:

1. overview

Write a concise 1-3 sentence description of what this chunk discusses.

2. topics

Use short normalized topic labels.

Good examples:

- blood pressure
- cardiovascular risk
- hematocrit
- lipids
- fertility
- kidney health
- liver health
- estrogen management
- testosterone suppression
- blood testing
- injection practices
- acne
- hair loss
- sleep
- insulin sensitivity

Avoid unnecessarily different names for the same topic.

3. drugs_mentioned

Use generic drug names whenever possible.

Examples:

Ozempic -> semaglutide
Arimidex -> anastrozole

Include a substance only if it receives meaningful discussion in this chunk.
Do not include every passing drug mention.

4. topic_spans

Identify useful transcript ranges where an important topic is discussed.
Use the narrowest reasonable range that still contains the discussion.
Return no more than 5 important topic spans for this chunk.

5. key_points

Identify important claims, positions, observations, or recommendations
MADE BY THE SPEAKER.

Phrase them explicitly as speaker claims.

Prefer:

"The speaker argues that blood pressure should be monitored regularly."

Do not write:

"Blood pressure should be monitored regularly."

Return no more than 5 important key points.

6. Evidence

Everything you return must be supported by the supplied transcript.
Do not infer content that is not present.

7. Structured output

Keep all strings concise.
Complete the entire requested JSON object.
Do not stop partway through a string or object.


VIDEO TITLE:

{title or "[missing]"}


VIDEO DESCRIPTION:

{(description or "[missing]")[:3000]}


TIMESTAMPED TRANSCRIPT CHUNK:

{transcript}
""".strip()

    result = structured_chat(
        model=model,
        schema=ChunkSummary,
        prompt=prompt,
        attempts=llm_attempts,
    )

    assert isinstance(result, ChunkSummary)
    return result


def resolve_chunk_summary(
    *,
    summary: ChunkSummary,
    chunk: list[dict[str, Any]],
    chunk_index: int,
) -> dict[str, Any]:
    topic_spans: list[dict[str, Any]] = []

    for span in summary.topic_spans:
        resolved = resolve_segment_range(
            start_segment_id=span.start_segment_id,
            end_segment_id=span.end_segment_id,
            chunk=chunk,
        )

        if resolved is None:
            print(
                f"[summary-warning] ignored invalid topic span refs "
                f"{span.start_segment_id!r} -> {span.end_segment_id!r}"
            )
            continue

        topic_spans.append(
            {
                "topic": span.topic,
                "note": span.note,
                **resolved,
            }
        )

    key_points: list[dict[str, Any]] = []

    for point in summary.key_points:
        resolved = resolve_segment_range(
            start_segment_id=point.start_segment_id,
            end_segment_id=point.end_segment_id,
            chunk=chunk,
        )

        if resolved is None:
            print(
                f"[summary-warning] ignored invalid key-point refs "
                f"{point.start_segment_id!r} -> {point.end_segment_id!r}"
            )
            continue

        key_points.append(
            {
                "point": point.point,
                **resolved,
            }
        )

    return {
        "chunk_index": chunk_index,
        "start_seconds": chunk[0]["start"],
        "end_seconds": chunk[-1]["end"],
        "overview": summary.overview,
        "topics": summary.topics,
        "drugs_mentioned": summary.drugs_mentioned,
        "topic_spans": topic_spans,
        "key_points": key_points,
    }


def load_summary_cache(
    *,
    path: Path,
    model: str,
    chunk_chars: int,
    segment_count: int,
) -> dict[str, Any]:
    default = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "model": model,
        "chunk_chars": chunk_chars,
        "segment_count": segment_count,
        "chunks": [],
    }

    if not path.exists():
        return default

    try:
        with path.open("r", encoding="utf-8") as file:
            cache = json.load(file)
    except Exception:
        return default

    if (
        cache.get("schema_version") != SUMMARY_SCHEMA_VERSION
        or cache.get("model") != model
        or cache.get("chunk_chars") != chunk_chars
        or cache.get("segment_count") != segment_count
    ):
        return default

    return cache


def create_final_summary(
    *,
    model: str,
    title: str,
    description: str,
    chunks: list[dict[str, Any]],
    llm_attempts: int,
) -> FinalVideoSummary:
    compact_chunks = []

    for chunk in chunks:
        compact_chunks.append(
            {
                "chunk_index": chunk["chunk_index"],
                "start_seconds": chunk["start_seconds"],
                "end_seconds": chunk["end_seconds"],
                "overview": chunk["overview"],
                "topics": chunk["topics"],
                "drugs_mentioned": chunk["drugs_mentioned"],
                "key_points": [
                    point["point"]
                    for point in chunk["key_points"]
                ],
            }
        )

    source_material = json.dumps(
        compact_chunks,
        ensure_ascii=False,
    )

    prompt = f"""
Create a concise source-level summary for a YouTube video about PED
harm reduction.

You are given summaries of every portion of the transcript.

This is NOT medical advice and NOT a fact-checking task.

The goal is to help a future research agent decide whether the original
video is relevant to a research question.

RULES:

1. executive_summary

Write a concise 2-4 sentence technical overview of the main content of
the entire video.

Describe what the video or speaker discusses.
Do not present the speaker's claims as established medical facts.

2. topics

Return normalized major topics covered across the full video.
Do not include trivial passing topics.

3. drugs_mentioned

Use generic names whenever possible.
Include drugs only when they receive meaningful discussion.

4. source_value

In one sentence, explain what this video would be especially useful as
a source for.

5. Evidence

Do not invent any information that is not present in the supplied
chunk summaries.

6. Structured output

Keep all strings concise.
Complete the entire requested JSON object.
Do not stop partway through a string or object.


VIDEO TITLE:

{title or "[missing]"}


VIDEO DESCRIPTION:

{(description or "[missing]")[:3000]}


SUMMARIES OF THE COMPLETE TRANSCRIPT:

{source_material}
""".strip()

    result = structured_chat(
        model=model,
        schema=FinalVideoSummary,
        prompt=prompt,
        attempts=llm_attempts,
    )

    assert isinstance(result, FinalVideoSummary)
    return result


def summarize_transcript(
    *,
    video_id: str,
    metadata: dict[str, Any],
    segments: list[dict[str, Any]],
    model: str,
    chunk_chars: int,
    cache_dir: Path,
    llm_attempts: int,
) -> dict[str, Any]:
    if not segments:
        return {
            "executive_summary": "No usable speech transcript was produced.",
            "topics": [],
            "drugs_mentioned": [],
            "source_value": (
                "The video could not be indexed from its speech transcript."
            ),
            "topic_spans": [],
            "key_points": [],
            "model": model,
            "chunk_count": 0,
        }

    chunks = build_transcript_chunks(
        segments,
        chunk_chars,
    )

    cache_path = summary_cache_path(
        cache_dir,
        video_id,
    )

    cache = load_summary_cache(
        path=cache_path,
        model=model,
        chunk_chars=chunk_chars,
        segment_count=len(segments),
    )

    completed = {
        int(item["chunk_index"]): item
        for item in cache.get("chunks", [])
    }

    print(
        f"[summary] {video_id}: "
        f"{len(chunks)} chunk(s)"
    )

    for index, chunk in enumerate(chunks):
        if index in completed:
            print(
                f"[summary-cache] "
                f"{video_id} "
                f"chunk {index + 1}/{len(chunks)}"
            )
            continue

        print(
            f"[summarize] "
            f"{video_id} "
            f"chunk {index + 1}/{len(chunks)}"
        )

        summary = summarize_chunk(
            model=model,
            chunk=chunk,
            chunk_number=index + 1,
            total_chunks=len(chunks),
            title=metadata.get("title") or "",
            description=metadata.get("description") or "",
            llm_attempts=llm_attempts,
        )

        completed[index] = resolve_chunk_summary(
            summary=summary,
            chunk=chunk,
            chunk_index=index,
        )

        cache["chunks"] = [
            completed[key]
            for key in sorted(completed)
        ]

        atomic_write_json(
            cache_path,
            cache,
        )

    resolved_chunks = [
        completed[index]
        for index in range(len(chunks))
    ]

    print(
        f"[summary-final] {video_id}"
    )

    final_summary = create_final_summary(
        model=model,
        title=metadata.get("title") or "",
        description=metadata.get("description") or "",
        chunks=resolved_chunks,
        llm_attempts=llm_attempts,
    )

    all_topic_spans: list[dict[str, Any]] = []
    all_key_points: list[dict[str, Any]] = []

    for chunk in resolved_chunks:
        all_topic_spans.extend(chunk["topic_spans"])
        all_key_points.extend(chunk["key_points"])

    all_topic_spans.sort(
        key=lambda item: item["start_seconds"]
    )
    all_key_points.sort(
        key=lambda item: item["start_seconds"]
    )

    return {
        "executive_summary": final_summary.executive_summary,
        "topics": final_summary.topics,
        "drugs_mentioned": final_summary.drugs_mentioned,
        "source_value": final_summary.source_value,
        "topic_spans": all_topic_spans,
        "key_points": all_key_points,
        "model": model,
        "chunk_count": len(chunks),
    }


def process_video(
    *,
    video_id: str,
    audio_path: Path | None,
    raw_dir: Path,
    summary_cache_dir: Path,
    output_dir: Path,
    whisper: BatchedInferencePipeline,
    whisper_model_name: str,
    batch_size: int,
    language: str | None,
    summary_model: str,
    summary_chunk_chars: int,
    llm_attempts: int,
    keep_audio: bool,
) -> None:
    if video_is_complete(
        output_dir,
        video_id,
    ):
        print(
            f"[skip] {video_id} already complete"
        )

        if audio_path is not None and not keep_audio:
            remove_audio(audio_path)

        return

    raw_path = raw_transcript_path(
        raw_dir,
        video_id,
    )

    if raw_path.exists():
        print(
            f"[recover-transcript] {video_id}"
        )

        with raw_path.open("r", encoding="utf-8") as file:
            raw = json.load(file)

    else:
        if audio_path is None:
            raise RuntimeError(
                f"No audio or raw transcript available for {video_id}"
            )

        metadata = load_metadata(
            audio_path,
            video_id,
        )

        print(
            f"[transcribe] {video_id}"
        )

        (
            segments,
            full_text,
            detected_language,
            language_probability,
        ) = transcribe_audio(
            audio_path=audio_path,
            model=whisper,
            batch_size=batch_size,
            language=language,
        )

        raw = {
            "metadata": metadata,
            "transcription": {
                "model": whisper_model_name,
                "language": detected_language,
                "language_probability": language_probability,
            },
            "text": full_text,
            "segments": segments,
        }

        atomic_write_json(
            raw_path,
            raw,
        )

        print(
            f"[transcribed] "
            f"{video_id}: "
            f"{len(segments)} segments"
        )

    metadata = raw["metadata"]
    segments = raw["segments"]
    full_text = raw["text"]

    summary = summarize_transcript(
        video_id=video_id,
        metadata=metadata,
        segments=segments,
        model=summary_model,
        chunk_chars=summary_chunk_chars,
        cache_dir=summary_cache_dir,
        llm_attempts=llm_attempts,
    )

    result = {
        **metadata,
        "summary": summary,
        "transcription": raw["transcription"],
        "text": full_text,
        "segments": segments,
    }

    output_json = final_json_path(
        output_dir,
        video_id,
    )
    output_txt = final_txt_path(
        output_dir,
        video_id,
    )

    atomic_write_json(
        output_json,
        result,
    )
    atomic_write_text(
        output_txt,
        full_text + "\n",
    )

    raw_path.unlink(missing_ok=True)
    summary_cache_path(
        summary_cache_dir,
        video_id,
    ).unlink(missing_ok=True)

    if audio_path is not None and not keep_audio:
        remove_audio(audio_path)

    print(
        f"[done] {video_id}"
    )


def worker_main(
    *,
    jobs: queue.Queue[tuple[str, Path | None] | None],
    fatal_event: threading.Event,
    raw_dir: Path,
    summary_cache_dir: Path,
    output_dir: Path,
    whisper_model_name: str,
    device: str,
    compute_type: str,
    batch_size: int,
    language: str | None,
    summary_model: str,
    summary_chunk_chars: int,
    llm_attempts: int,
    max_consecutive_llm_failures: int,
    keep_audio: bool,
) -> None:
    print(
        f"[model] loading "
        f"{whisper_model_name} "
        f"on {device} "
        f"({compute_type})"
    )

    base_model = WhisperModel(
        whisper_model_name,
        device=device,
        compute_type=compute_type,
    )

    whisper = BatchedInferencePipeline(
        model=base_model
    )

    print("[model] Whisper ready")

    consecutive_llm_failures = 0

    while True:
        job = jobs.get()

        if job is None:
            jobs.task_done()
            return

        video_id, audio_path = job

        if fatal_event.is_set():
            print(
                f"[abort-skip] {video_id} "
                "pipeline is stopping after repeated LLM failures"
            )
            jobs.task_done()
            continue

        try:
            process_video(
                video_id=video_id,
                audio_path=audio_path,
                raw_dir=raw_dir,
                summary_cache_dir=summary_cache_dir,
                output_dir=output_dir,
                whisper=whisper,
                whisper_model_name=whisper_model_name,
                batch_size=batch_size,
                language=language,
                summary_model=summary_model,
                summary_chunk_chars=summary_chunk_chars,
                llm_attempts=llm_attempts,
                keep_audio=keep_audio,
            )

            consecutive_llm_failures = 0

        except StructuredOutputError as exc:
            consecutive_llm_failures += 1

            print(
                f"[ERROR] {video_id}: {exc}",
                file=sys.stderr,
            )
            print(
                f"[llm-failures] "
                f"{consecutive_llm_failures}/"
                f"{max_consecutive_llm_failures} consecutive video(s)",
                file=sys.stderr,
            )

            if (
                consecutive_llm_failures
                >= max_consecutive_llm_failures
            ):
                print(
                    "[FATAL] repeated LLM failures detected; "
                    "stopping new downloads. Existing staging data "
                    "has been preserved for the next run.",
                    file=sys.stderr,
                )
                fatal_event.set()

        except Exception as exc:
            print(
                f"[ERROR] "
                f"{video_id}: "
                f"{type(exc).__name__}: "
                f"{exc}",
                file=sys.stderr,
            )

        finally:
            jobs.task_done()


def enumerate_video_ids(url: str) -> list[str]:
    cmd = [
        "yt-dlp",
        "--flat-playlist",
        "--ignore-errors",
        "--no-warnings",
        "--print",
        "%(id)s",
        url,
    ]

    result = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "yt-dlp failed while enumerating videos"
        )

    ids: list[str] = []
    seen: set[str] = set()

    for line in result.stdout.splitlines():
        video_id = line.strip()

        if len(video_id) != 11:
            continue

        if video_id in seen:
            continue

        seen.add(video_id)
        ids.append(video_id)

    if not ids:
        raise RuntimeError(
            "No YouTube videos found."
        )

    return ids


def download_video(
    *,
    video_id: str,
    audio_dir: Path,
    concurrent_fragments: int,
    sleep_min: float,
    sleep_max: float,
) -> Path | None:
    existing = find_audio_for_id(
        audio_dir,
        video_id,
    )

    if existing is not None:
        return existing

    url = (
        "https://www.youtube.com/"
        f"watch?v={video_id}"
    )

    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f",
        "bestaudio/best",
        "--write-info-json",
        "--continue",
        "--retries",
        "infinite",
        "--fragment-retries",
        "infinite",
        "--concurrent-fragments",
        str(concurrent_fragments),
        "--sleep-requests",
        "1",
        "--sleep-interval",
        str(sleep_min),
        "--max-sleep-interval",
        str(sleep_max),
        "-o",
        str(audio_dir / "%(id)s.%(ext)s"),
        "--no-warnings",
        "--print",
        "after_move:%(filepath)s",
        url,
    ]

    result = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        check=False,
    )

    if result.returncode != 0:
        print(
            f"[download-error] "
            f"{video_id}: "
            f"yt-dlp exited {result.returncode}",
            file=sys.stderr,
        )
        return None

    for line in reversed(
        result.stdout.splitlines()
    ):
        path = Path(line.strip())

        if (
            path.exists()
            and path.suffix.lower() in AUDIO_EXTENSIONS
        ):
            return path

    return find_audio_for_id(
        audio_dir,
        video_id,
    )


def preflight(summary_model: str) -> None:
    if shutil.which("yt-dlp") is None:
        raise RuntimeError(
            "yt-dlp is not available on PATH."
        )

    try:
        show(summary_model)
    except Exception as exc:
        raise RuntimeError(
            f"Could not access Ollama model "
            f"{summary_model!r}.\n\n"
            f"Make sure Ollama is running and run:\n\n"
            f"    ollama pull {summary_model}"
        ) from exc


def discover_recoverable_ids(
    *,
    audio_dir: Path,
    raw_dir: Path,
    output_dir: Path,
) -> list[str]:
    ids: set[str] = set()

    if raw_dir.exists():
        for path in raw_dir.glob("*.json"):
            video_id = path.stem

            if not video_is_complete(
                output_dir,
                video_id,
            ):
                ids.add(video_id)

    if audio_dir.exists():
        for path in audio_dir.iterdir():
            if (
                path.is_file()
                and path.suffix.lower() in AUDIO_EXTENSIONS
            ):
                video_id = path.stem

                if not video_is_complete(
                    output_dir,
                    video_id,
                ):
                    ids.add(video_id)

    return sorted(ids)


def main() -> int:
    args = parse_args()

    audio_dir = args.work_dir / "audio"
    raw_dir = args.work_dir / "raw-transcripts"
    summary_cache_dir = args.work_dir / "summary-cache"

    audio_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_cache_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    compute_type = args.compute_type

    if compute_type is None:
        compute_type = (
            "float16"
            if args.device == "cuda"
            else "int8"
        )

    preflight(args.summary_model)

    video_ids = enumerate_video_ids(args.url)

    print(
        f"[playlist] "
        f"{len(video_ids)} "
        f"video(s) discovered"
    )

    jobs: queue.Queue[
        tuple[str, Path | None] | None
    ] = queue.Queue(
        maxsize=args.queue_size
    )

    fatal_event = threading.Event()

    worker = threading.Thread(
        target=worker_main,
        kwargs={
            "jobs": jobs,
            "fatal_event": fatal_event,
            "raw_dir": raw_dir,
            "summary_cache_dir": summary_cache_dir,
            "output_dir": args.output_dir,
            "whisper_model_name": args.whisper_model,
            "device": args.device,
            "compute_type": compute_type,
            "batch_size": args.batch_size,
            "language": args.language,
            "summary_model": args.summary_model,
            "summary_chunk_chars": args.summary_chunk_chars,
            "llm_attempts": args.llm_attempts,
            "max_consecutive_llm_failures": (
                args.max_consecutive_llm_failures
            ),
            "keep_audio": args.keep_audio,
        },
        daemon=False,
    )

    worker.start()

    scheduled: set[str] = set()

    try:
        recoverable = set(
            discover_recoverable_ids(
                audio_dir=audio_dir,
                raw_dir=raw_dir,
                output_dir=args.output_dir,
            )
        )

        for video_id in video_ids:
            if video_id not in recoverable:
                continue
            if fatal_event.is_set():
                break

            audio_path = find_audio_for_id(
                audio_dir,
                video_id,
            )

            print(f"[recover] {video_id}")

            jobs.put(
                (
                    video_id,
                    audio_path,
                )
            )
            scheduled.add(video_id)

        for index, video_id in enumerate(
            video_ids,
            start=1,
        ):
            if fatal_event.is_set():
                print(
                    "[pipeline] stopping downloads because "
                    "the LLM failure limit was reached",
                    file=sys.stderr,
                )
                break

            if video_is_complete(
                args.output_dir,
                video_id,
            ):
                print(
                    f"[skip] "
                    f"{index}/{len(video_ids)} "
                    f"{video_id} complete"
                )
                continue

            if video_id in scheduled:
                continue

            raw_path = raw_transcript_path(
                raw_dir,
                video_id,
            )

            if raw_path.exists():
                print(
                    f"[recover-transcript] {video_id}"
                )

                jobs.put(
                    (
                        video_id,
                        find_audio_for_id(
                            audio_dir,
                            video_id,
                        ),
                    )
                )
                scheduled.add(video_id)
                continue

            audio_path = find_audio_for_id(
                audio_dir,
                video_id,
            )

            if audio_path is None:
                print(
                    f"[download] "
                    f"{index}/{len(video_ids)} "
                    f"{video_id}"
                )

                audio_path = download_video(
                    video_id=video_id,
                    audio_dir=audio_dir,
                    concurrent_fragments=args.concurrent_fragments,
                    sleep_min=args.sleep_min,
                    sleep_max=args.sleep_max,
                )

            if fatal_event.is_set():
                print(
                    f"[abort-hold] {video_id} "
                    "download preserved for next run"
                )
                break

            if audio_path is None:
                print(
                    f"[skip-error] {video_id}",
                    file=sys.stderr,
                )
                continue

            print(f"[queued] {video_id}")

            jobs.put(
                (
                    video_id,
                    audio_path,
                )
            )
            scheduled.add(video_id)

        jobs.join()

    finally:
        jobs.put(None)
        worker.join()

    if fatal_event.is_set():
        print(
            "[pipeline] aborted after repeated LLM failures. "
            "Downloaded audio, raw Whisper transcripts, and successful "
            "summary chunks were preserved.",
            file=sys.stderr,
        )
        return 2

    print("[pipeline] complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
