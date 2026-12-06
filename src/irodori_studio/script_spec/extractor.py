"""Span extraction, standalone kiss-SFX detection, gap_after computation, and provisional chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .schema import Chunk, ScriptJob, ScriptMode, Span, SpanKind, SpeakerSpec
from .transforms import (
    KISS_TOKENS_BASE,
    SFX_LEAK_VOICES_BASE,
    apply_provisional_transforms,
    split_to_80_chars,
    strip_whitespace,
)

# Section 0 & 6.1 Scene break lines
_SCENE_BREAK_RE = re.compile(r"^\s*(?:<<<SCENE>>>|＊＊＊|\*\*\*)\s*$")

# Section 6.5 standalone kiss-SFX detection regex
_SFX_BRACKET_RE = re.compile(r"[「」『』（）]")
_SFX_KEY_ROOT_RE = re.compile(r"(?:ちゅ|れろ|ぺろ|じゅ)")
_SFX_KISS_PART = (
    "(?:"
    + "|".join(re.escape(tok) for tok in KISS_TOKENS_BASE)
    + ")[うぁ]?[ッっ]*[ー～]*"
)
_SFX_LEAK_PART = (
    "(?:"
    + "|".join(re.escape(tok) for tok in SFX_LEAK_VOICES_BASE)
    + ")[ー～っッ]*"
)
_SFX_DELIM_PART = r"[、・…‥。♡♥ \t\u3000]+"
_SFX_FULL_LINE_RE = re.compile(
    rf"^(?:{_SFX_DELIM_PART})?(?:(?:{_SFX_KISS_PART}|{_SFX_LEAK_PART})(?:{_SFX_DELIM_PART})?)+$"
)

_OPEN_TO_CLOSE: dict[str, tuple[str, SpanKind]] = {
    "「": ("」", "line"),
    "『": ("』", "line"),
    "（": ("）", "thought"),
}


def is_scene_break_line(line: str) -> bool:
    return bool(_SCENE_BREAK_RE.match(line))


def is_standalone_kiss_sfx_line(line: str) -> bool:
    """Section 6.5 strict criteria for standalone kiss-SFX narration line."""
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return False
    if _SFX_BRACKET_RE.search(stripped):
        return False
    without_hearts = stripped.replace("♡", "").replace("♥", "")
    if not _SFX_KEY_ROOT_RE.search(without_hearts):
        return False
    return bool(_SFX_FULL_LINE_RE.match(stripped))


@dataclass
class _RawSegment:
    kind: SpanKind | str  # "line" | "thought" | "sfx" | "narration" | "scene_break" | "gap"
    text: str
    start_pos: int
    end_pos: int


def _scan_novel_segments(novel_text: str, *, include_narration: bool = False) -> list[_RawSegment]:
    """Scan novel text preserving bracket nesting (nested 『』 stays inside outer span per Section 1)."""
    normalized = novel_text.replace("\r\n", "\n").replace("\r", "\n")
    segments: list[_RawSegment] = []

    i = 0
    n = len(normalized)
    gap_start = 0

    def _flush_outside(start: int, end: int) -> None:
        if end <= start:
            return
        chunk = normalized[start:end]
        pos = start
        for raw_line in chunk.splitlines(keepends=True):
            line_text = raw_line.rstrip("\n")
            line_end = pos + len(raw_line)
            if is_scene_break_line(line_text):
                segments.append(_RawSegment("scene_break", "", pos, line_end))
            elif is_standalone_kiss_sfx_line(line_text):
                segments.append(_RawSegment("sfx", line_text.strip(), pos, line_end))
            else:
                if include_narration and line_text.strip():
                    segments.append(_RawSegment("narration", line_text.strip(), pos, line_end))
                else:
                    segments.append(_RawSegment("gap", line_text, pos, line_end))
            pos = line_end

    while i < n:
        ch = normalized[i]
        if ch in _OPEN_TO_CLOSE:
            close_ch, kind = _OPEN_TO_CLOSE[ch]
            # Find matching closing bracket, keeping nested 『』 inside outer span
            j = i + 1
            depth = 1
            nested_double_depth = 0
            while j < n:
                c = normalized[j]
                if ch != "『" and c == "『":
                    nested_double_depth += 1
                elif ch != "『" and c == "』" and nested_double_depth > 0:
                    nested_double_depth -= 1
                elif c == ch:
                    depth += 1
                elif c == close_ch and nested_double_depth == 0:
                    depth -= 1
                    if depth == 0:
                        break
                j += 1

            if j < n and depth == 0:
                _flush_outside(gap_start, i)
                inner = normalized[i + 1 : j]
                segments.append(_RawSegment(kind, inner, i, j + 1))
                i = j + 1
                gap_start = i
                continue
        i += 1

    _flush_outside(gap_start, n)
    return segments


def _compute_gap_after(between_segments: list[_RawSegment]) -> tuple[float, bool]:
    """Compute Section 6.1 gap_after: 3.0s across scene break, else min(3.0, 0.4 + chars * 0.025)."""
    if any(seg.kind == "scene_break" for seg in between_segments):
        return 3.0, True
    non_ws = sum(len(strip_whitespace(seg.text)) for seg in between_segments if seg.kind == "gap")
    gap = min(3.0, 0.4 + non_ws * 0.025)
    return round(gap, 3), False


def _context_snippet(text: str, pos: int, window: int = 80, direction: str = "before") -> str:
    if direction == "before":
        snippet = text[max(0, pos - window) : pos]
    else:
        snippet = text[pos : min(len(text), pos + window)]
    return re.sub(r"\s+", " ", snippet).strip()


def extract_novel_to_job(
    novel_text: str,
    *,
    project_name: str = "novel_project",
    mode: ScriptMode = "r18_strict",
    speakers: dict[str, SpeakerSpec] | None = None,
    default_speaker: str = "",
    narrator_speaker: str | None = None,
    replacement_table: dict[str, str] | None = None,
    ignore_symbols: list[str] | None = None,
    auto_assign_default_speaker: bool = False,
    strict_censored_check: bool = True,
) -> ScriptJob:
    """Step 1 of the note specification: extract spans, compute gaps, and build provisional chunks."""
    include_narration = mode == "general_novel"
    rep_table = replacement_table or {}
    ign_syms = ignore_symbols if ignore_symbols is not None else ["♡", "♥"]
    speaker_map = dict(speakers or {})

    if not default_speaker and speaker_map:
        default_speaker = next(iter(speaker_map.keys()))

    normalized = novel_text.replace("\r\n", "\n").replace("\r", "\n")
    raw_segments = _scan_novel_segments(normalized, include_narration=include_narration)

    spoken_indices = [
        idx
        for idx, seg in enumerate(raw_segments)
        if seg.kind in ("line", "thought", "sfx", "narration")
    ]

    spans: list[Span] = []
    chunks: list[Chunk] = []
    warnings: list[str] = []
    chunk_counter = 0

    for order_idx, seg_idx in enumerate(spoken_indices):
        seg = raw_segments[seg_idx]
        if order_idx + 1 < len(spoken_indices):
            next_seg_idx = spoken_indices[order_idx + 1]
            between = raw_segments[seg_idx + 1 : next_seg_idx]
            gap_after, has_scene_break = _compute_gap_after(between)
        else:
            gap_after, has_scene_break = 0.4, False

        span_id = order_idx + 1
        kind: SpanKind = seg.kind  # type: ignore[assignment]

        # Initial speaker assignment
        if kind == "narration":
            assigned_speaker = narrator_speaker or default_speaker or "ナレーター"
        elif kind == "sfx":
            if spans and spans[-1].speaker not in ("SKIP", "要確認", ""):
                assigned_speaker = spans[-1].speaker
            else:
                assigned_speaker = default_speaker or "要確認"
        else:
            if auto_assign_default_speaker and default_speaker:
                assigned_speaker = default_speaker
            else:
                assigned_speaker = "要確認"

        span = Span(
            span_id=span_id,
            kind=kind,
            display_text=seg.text,
            speaker=assigned_speaker,
            gap_after=gap_after,
            scene_break_after=has_scene_break,
            context_before=_context_snippet(normalized, seg.start_pos, direction="before"),
            context_after=_context_snippet(normalized, seg.end_pos, direction="after"),
        )
        spans.append(span)

        # Provisional synthesis transforms (Section 6.6)
        if kind == "narration":
            provisional_texts = split_to_80_chars(span.display_text, max_len=80)
            unregistered: list[str] = []
        else:
            res = apply_provisional_transforms(
                span.display_text,
                is_sfx_span=(kind == "sfx"),
                replacement_table=rep_table,
                ignore_symbols=ign_syms,
                max_chunk_len=80,
            )
            provisional_texts = res.chunks
            unregistered = res.unregistered_censored

        for u in unregistered:
            msg = f"[未登録伏せ字警告] span #{span_id}: 「{u}」に置換漏れ 〇/○/◯ が残っています。"
            warnings.append(msg)

        for sub_idx, synth_text in enumerate(provisional_texts):
            chunk_counter += 1
            is_last_in_span = sub_idx == len(provisional_texts) - 1
            chunks.append(
                Chunk(
                    chunk_index=chunk_counter,
                    span_id=span_id,
                    kind=kind,
                    speaker=span.speaker,
                    text=synth_text,
                    gap_after=span.gap_after if is_last_in_span else 0.2,
                    display_text=span.display_text,
                    is_moaning=False,
                )
            )

    if strict_censored_check and warnings and mode == "r18_strict":
        # Keep warnings inside job so agent/UI stops and resolves them before synthesis
        pass

    job = ScriptJob(
        project_name=project_name,
        mode=mode,
        default_speaker=default_speaker,
        narrator_speaker=narrator_speaker,
        speakers=speaker_map,
        spans=spans,
        chunks=chunks,
        warnings=warnings,
        stats={
            "span_count": len(spans),
            "provisional_chunk_count": len(chunks),
            "sfx_span_count": sum(1 for s in spans if s.kind == "sfx"),
            "unregistered_censored_count": len(warnings),
        },
    )
    return job


def rebuild_chunks_from_spans(
    job: ScriptJob,
    *,
    replacement_table: dict[str, str] | None = None,
    ignore_symbols: list[str] | None = None,
) -> list[str]:
    """Rebuild provisional chunks from current spans (respecting SKIP and updated speakers)."""
    rep_table = replacement_table or {}
    ign_syms = ignore_symbols if ignore_symbols is not None else ["♡", "♥"]
    new_chunks: list[Chunk] = []
    warnings: list[str] = []
    counter = 0

    for span in job.spans:
        if span.speaker == "SKIP":
            continue
        if span.kind == "narration":
            texts = split_to_80_chars(span.display_text, max_len=80)
            unregistered: list[str] = []
        else:
            res = apply_provisional_transforms(
                span.display_text,
                is_sfx_span=(span.kind == "sfx"),
                replacement_table=rep_table,
                ignore_symbols=ign_syms,
                max_chunk_len=80,
            )
            texts = res.chunks
            unregistered = res.unregistered_censored

        for u in unregistered:
            warnings.append(
                f"[未登録伏せ字警告] span #{span.span_id}: 「{u}」に置換漏れ 〇/○/◯ が残っています。"
            )

        for idx, synth_text in enumerate(texts):
            counter += 1
            is_last = idx == len(texts) - 1
            new_chunks.append(
                Chunk(
                    chunk_index=counter,
                    span_id=span.span_id,
                    kind=span.kind,
                    speaker=span.speaker,
                    text=synth_text,
                    gap_after=span.gap_after if is_last else 0.2,
                    display_text=span.display_text,
                    is_moaning=False,
                )
            )

    job.chunks = new_chunks
    job.warnings = warnings
    return warnings

