"""Moaning judgment aggregation, unified rule application, conflict check, dry-run, and backup (Sections 4 & 5)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .extractor import rebuild_chunks_from_spans
from .schema import Chunk, ScriptJob, Span
from .transforms import (
    apply_moaning_pattern_c,
    apply_replacement_table,
    normalize_censored_circles,
    split_to_80_chars,
)


@dataclass
class ConflictItem:
    """Collision where same (speaker, synthesis_text) appears in both moaning and normal spans (Section 5.3)."""

    speaker: str
    synthesis_text: str
    moaning_span_ids: list[int]
    normal_span_ids: list[int]


@dataclass
class MoaningApplyReport:
    """Summary returned by dry-run or live application of Section 3.3 / 5.4 rules."""

    dry_run: bool
    applied: bool
    cond1_span_ids: list[int]
    cond2_span_ids: list[int]
    cond2_only_span_ids: list[int]
    exception_span_ids: list[int]
    target_span_ids: list[int]
    sfx_span_ids: list[int]
    chunks_before: int
    chunks_after: int
    caption_registration_count: int
    conflicts: list[ConflictItem] = field(default_factory=list)
    unregistered_censored_warnings: list[str] = field(default_factory=list)
    unresolved_speaker_span_ids: list[int] = field(default_factory=list)
    backup_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_condition2_spans(
    spans: list[Span],
    moaning_lexicon: list[str],
    replacement_table: dict[str, str] | None = None,
) -> list[int]:
    """Section 4.3 Condition ②: mechanical vocabulary scan over line & thought spans only.

    Matches both original (◯→〇 normalized) display text and post-replacement text so censored
    and uncensored variants are both caught without omission.
    """
    terms = [normalize_censored_circles(t.strip()) for t in moaning_lexicon if t and t.strip()]
    if not terms:
        return []
    rep_table = replacement_table or {}
    matched: list[int] = []

    for span in spans:
        if span.kind not in ("line", "thought"):
            continue
        if span.speaker == "SKIP":
            continue
        disp_norm = normalize_censored_circles(span.display_text)
        replaced = apply_replacement_table(span.display_text, rep_table)
        if any((term in disp_norm) or (term in replaced) for term in terms):
            matched.append(span.span_id)

    return matched


def apply_moaning_rules(
    job: ScriptJob,
    *,
    cond1_span_ids: list[int] | set[int],
    moaning_lexicon: list[str],
    exception_span_ids: list[int] | set[int] = (),
    replacement_table: dict[str, str] | None = None,
    ignore_symbols: list[str] | None = None,
    dry_run: bool = False,
    backup_dir: str | Path | None = None,
    allow_unresolved_speakers: bool = False,
) -> MoaningApplyReport:
    """Execute Sections 5.4 & 3.3 deterministically:
    1. Union Condition ① (AI) + Condition ② (mechanical lexicon) - Section 5.3 exceptions.
    2. Build provisional chunks from spans (respecting SKIP).
    3. For target moaning spans: concatenate provisional chunks -> apply Pattern C (🥵) ->
       re-split to 80 chars -> register `speaker × synthesis_text -> moaning caption + seed`.
    4. For standalone kiss-SFX spans (Section 5.5): register moaning caption + sfx/default seed.
    5. Run collision check (`speaker × synthesis_text` appearing in both moaning and normal).
    6. Abort on conflicts (or unresolved speakers unless allowed); save backup before mutating.
    """
    rep_table = replacement_table or {}
    ign_syms = ignore_symbols if ignore_symbols is not None else ["♡", "♥"]

    # Work on a shallow copy of chunks/spans for dry-run safety
    working = ScriptJob.from_dict(job.to_dict())
    chunks_before = len(working.chunks)

    unresolved = [
        s.span_id
        for s in working.spans
        if s.speaker in ("", "要確認")
    ]

    unregistered_warnings = rebuild_chunks_from_spans(
        working,
        replacement_table=rep_table,
        ignore_symbols=ign_syms,
    )

    valid_moan_candidates = {
        s.span_id
        for s in working.spans
        if s.kind in ("line", "thought") and s.speaker != "SKIP"
    }
    cond1_set = {int(sid) for sid in cond1_span_ids if int(sid) in valid_moan_candidates}
    cond2_list = detect_condition2_spans(
        working.spans,
        moaning_lexicon=moaning_lexicon,
        replacement_table=rep_table,
    )
    cond2_set = set(cond2_list)
    cond2_only_set = cond2_set - cond1_set
    exc_set = {int(sid) for sid in exception_span_ids}
    target_set = (cond1_set | cond2_set) - exc_set

    sfx_span_ids = [
        s.span_id for s in working.spans if s.kind == "sfx" and s.speaker != "SKIP"
    ]
    sfx_set = set(sfx_span_ids)

    # Group provisional chunks by span_id
    chunks_by_span: dict[int, list[Chunk]] = {}
    for ch in working.chunks:
        chunks_by_span.setdefault(ch.span_id, []).append(ch)

    final_chunks: list[Chunk] = []
    caption_registry: dict[str, dict[str, dict[str, Any]]] = {}
    moaning_keys: dict[tuple[str, str], list[int]] = {}
    normal_keys: dict[tuple[str, str], list[int]] = {}

    chunk_counter = 0
    for span in working.spans:
        if span.speaker == "SKIP":
            span.is_moaning = False
            continue

        span_prov_chunks = chunks_by_span.get(span.span_id, [])
        if not span_prov_chunks:
            continue

        is_target_moan = span.span_id in target_set
        is_sfx = span.span_id in sfx_set
        spec = working.speakers.get(span.speaker)

        if is_target_moan:
            span.is_moaning = True
            sources: list[str] = []
            if span.span_id in cond1_set:
                sources.append("ai_cond1")
            if span.span_id in cond2_set:
                sources.append("lexicon_cond2")
            span.moaning_sources = sources
            span.moaning_excluded_exception = False

            concatenated = "".join(c.text for c in span_prov_chunks)
            transformed = apply_moaning_pattern_c(concatenated)
            resplit = split_to_80_chars(transformed, max_len=80)

            moan_caption = (
                span.custom_caption
                or (spec.moaning_caption if spec else "")
            )
            seed = (
                span.custom_seed
                if span.custom_seed is not None
                else (spec.default_seed if spec else working.default_seed)
            )

            for idx, txt in enumerate(resplit):
                chunk_counter += 1
                is_last = idx == len(resplit) - 1
                final_chunks.append(
                    Chunk(
                        chunk_index=chunk_counter,
                        span_id=span.span_id,
                        kind=span.kind,
                        speaker=span.speaker,
                        text=txt,
                        gap_after=span.gap_after if is_last else 0.2,
                        display_text=span.display_text,
                        is_moaning=True,
                    )
                )
                caption_registry.setdefault(span.speaker, {})[txt] = {
                    "seed": int(seed),
                    "caption": moan_caption,
                }
                moaning_keys.setdefault((span.speaker, txt), []).append(span.span_id)

        elif is_sfx:
            # Section 5.5: Standalone kiss-SFX chunks also use moaning caption + fixed seed
            span.is_moaning = True
            span.moaning_sources = ["sfx_rule"]
            moan_caption = (
                span.custom_caption
                or (spec.moaning_caption if spec else "")
            )
            seed = (
                span.custom_seed
                if span.custom_seed is not None
                else (
                    spec.sfx_seed
                    if (spec and spec.sfx_seed is not None)
                    else (spec.default_seed if spec else working.default_seed)
                )
            )
            for idx, prov in enumerate(span_prov_chunks):
                chunk_counter += 1
                is_last = idx == len(span_prov_chunks) - 1
                final_chunks.append(
                    Chunk(
                        chunk_index=chunk_counter,
                        span_id=span.span_id,
                        kind=span.kind,
                        speaker=span.speaker,
                        text=prov.text,
                        gap_after=span.gap_after if is_last else 0.2,
                        display_text=span.display_text,
                        is_moaning=True,
                    )
                )
                caption_registry.setdefault(span.speaker, {})[prov.text] = {
                    "seed": int(seed),
                    "caption": moan_caption,
                }
                moaning_keys.setdefault((span.speaker, prov.text), []).append(span.span_id)

        else:
            span.is_moaning = False
            span.moaning_excluded_exception = span.span_id in exc_set
            for idx, prov in enumerate(span_prov_chunks):
                chunk_counter += 1
                is_last = idx == len(span_prov_chunks) - 1
                final_chunks.append(
                    Chunk(
                        chunk_index=chunk_counter,
                        span_id=span.span_id,
                        kind=span.kind,
                        speaker=span.speaker,
                        text=prov.text,
                        gap_after=span.gap_after if is_last else 0.2,
                        display_text=span.display_text,
                        is_moaning=False,
                    )
                )
                if span.custom_caption is not None or span.custom_seed is not None:
                    cap = span.custom_caption or (spec.normal_caption if spec else "")
                    seed = (
                        span.custom_seed
                        if span.custom_seed is not None
                        else (spec.default_seed if spec else working.default_seed)
                    )
                    caption_registry.setdefault(span.speaker, {})[prov.text] = {
                        "seed": int(seed),
                        "caption": cap,
                    }
                else:
                    normal_keys.setdefault((span.speaker, prov.text), []).append(span.span_id)

    # Section 5.3 Conflict check: same (speaker, synthesis_text) in moaning AND normal
    conflicts: list[ConflictItem] = []
    for key, moan_sids in moaning_keys.items():
        if key in normal_keys:
            conflicts.append(
                ConflictItem(
                    speaker=key[0],
                    synthesis_text=key[1],
                    moaning_span_ids=sorted(set(moan_sids)),
                    normal_span_ids=sorted(set(normal_keys[key])),
                )
            )

    reg_count = sum(len(v) for v in caption_registry.values())
    blocked = bool(conflicts) or (bool(unresolved) and not allow_unresolved_speakers)

    backup_path_str: str | None = None
    applied = False

    if not dry_run and not blocked:
        if backup_dir is not None:
            bdir = Path(backup_dir)
            bdir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            bpath = bdir / f"backup_before_moaning_{ts}.json"
            bpath.write_text(
                json.dumps(
                    {
                        "chunks": [asdict(c) for c in job.chunks],
                        "caption_registry": job.caption_registry,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            backup_path_str = str(bpath)

        job.spans = working.spans
        job.chunks = final_chunks
        job.caption_registry = caption_registry
        job.warnings = unregistered_warnings
        job.stats.update(
            {
                "span_count": len(job.spans),
                "chunk_count": len(final_chunks),
                "sfx_span_count": len(sfx_span_ids),
                "cond1_count": len(cond1_set),
                "cond2_count": len(cond2_set),
                "cond2_only_count": len(cond2_only_set),
                "exception_count": len(exc_set),
                "moaning_target_count": len(target_set),
                "caption_registration_count": reg_count,
                "conflict_count": len(conflicts),
            }
        )
        applied = True

    return MoaningApplyReport(
        dry_run=dry_run,
        applied=applied,
        cond1_span_ids=sorted(cond1_set),
        cond2_span_ids=sorted(cond2_set),
        cond2_only_span_ids=sorted(cond2_only_set),
        exception_span_ids=sorted(exc_set),
        target_span_ids=sorted(target_set),
        sfx_span_ids=sorted(sfx_span_ids),
        chunks_before=chunks_before,
        chunks_after=len(final_chunks),
        caption_registration_count=reg_count,
        conflicts=conflicts,
        unregistered_censored_warnings=unregistered_warnings,
        unresolved_speaker_span_ids=unresolved,
        backup_path=backup_path_str,
    )

