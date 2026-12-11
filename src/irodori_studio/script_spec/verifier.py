"""Structural and Content Verification implementing Section 8 of the note.com specification."""

from __future__ import annotations

import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..audio_io import ChunkAudioRecord, compute_pcm_sha256
from ..preset_manager import PresetManager
from ..setting_preset_manager import SettingPresetManager
from ..tts_engine import BaseTTSEngine, SynthesizeParams
from .schema import ScriptJob
from .transforms import find_unregistered_censored_chars


@dataclass
class StructuralVerificationReport:
    """Section 8 structural verification report."""

    verification_level: str = "structural_only"
    passed: bool = True
    span_count: int = 0
    active_span_count: int = 0
    skip_span_count: int = 0
    unresolved_speaker_count: int = 0
    chunk_count: int = 0
    sfx_span_count: int = 0
    speaker_span_counts: dict[str, int] = field(default_factory=dict)
    speaker_chunk_counts: dict[str, int] = field(default_factory=dict)
    cond1_count: int = 0
    cond2_count: int = 0
    cond2_only_count: int = 0
    moaning_target_count: int = 0
    conflict_count: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        status = "✅ 合格" if self.passed else "❌ 要修正"
        lines = [
            f"### 構造照合レポート（照合レベル: `{self.verification_level}`）: {status}",
            f"- span総数: **{self.span_count}**（有効: {self.active_span_count} / SKIP: {self.skip_span_count} / 未確定: {self.unresolved_speaker_count} / キス擬音sfx: {self.sfx_span_count}）",
            f"- チャンク総数: **{self.chunk_count}**",
            f"- 喘ぎ対象統計: 条件①={self.cond1_count}, 条件②={self.cond2_count}（②単独追加={self.cond2_only_count}）, 合算対象={self.moaning_target_count}, 衝突={self.conflict_count}",
        ]
        if self.speaker_chunk_counts:
            sp_summary = ", ".join(
                f"{sp}: {cnt}チャンク" for sp, cnt in sorted(self.speaker_chunk_counts.items())
            )
            lines.append(f"- 話者別チャンク数: {sp_summary}")
        for err in self.errors:
            lines.append(f"- ❌ {err}")
        for warn in self.warnings:
            lines.append(f"- ⚠️ {warn}")
        return "\n".join(lines)


@dataclass
class SampleHashCheck:
    chunk_index: int
    speaker: str
    expected_hash: str
    regenerated_hash: str
    matched: bool


@dataclass
class AdjacentDuplicateIssue:
    chunk_index_a: int
    chunk_index_b: int
    speaker: str
    text_a: str
    text_b: str
    shared_hash: str


@dataclass
class ContentVerificationReport:
    """Section 8 full structural + content verification report."""

    verification_level: str = "structural_and_content"
    passed: bool = True
    structural: StructuralVerificationReport = field(default_factory=StructuralVerificationReport)
    checked_samples: list[SampleHashCheck] = field(default_factory=list)
    adjacent_duplicates: list[AdjacentDuplicateIssue] = field(default_factory=list)
    rebuild_ranges_by_speaker: dict[str, tuple[int, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        status = "✅ 合格" if self.passed else "❌ 不合格（再生成必要）"
        matched = sum(1 for s in self.checked_samples if s.matched)
        lines = [
            self.structural.to_markdown(),
            "",
            f"### 内容照合レポート（照合レベル: `{self.verification_level}`）: {status}",
            f"- 独立再生成サンプル照合: **{matched}/{len(self.checked_samples)} 一致**",
            f"- 隣接異テキスト同一音声検知: **{len(self.adjacent_duplicates)} 件**",
        ]
        for dup in self.adjacent_duplicates:
            lines.append(
                f"- ❌ 隣接重複: chunk #{dup.chunk_index_a} / #{dup.chunk_index_b} ({dup.speaker})"
            )
        if self.rebuild_ranges_by_speaker:
            lines.append("- 🔧 作り直し対象範囲（話者の最初の不良チャンク〜最終チャンク）:")
            for sp, (start_idx, end_idx) in self.rebuild_ranges_by_speaker.items():
                lines.append(f"  - `{sp}`: chunk #{start_idx} 〜 #{end_idx}")
        return "\n".join(lines)


def run_structural_verification(job: ScriptJob) -> StructuralVerificationReport:
    """Perform Section 8 structural checks on a ScriptJob."""
    errors: list[str] = []
    warnings: list[str] = list(job.warnings)

    span_by_id = {s.span_id: s for s in job.spans}
    skip_spans = [s for s in job.spans if s.speaker == "SKIP"]
    unresolved = [s for s in job.spans if s.speaker in ("", "要確認")]
    active_spans = [s for s in job.spans if s.speaker not in ("SKIP", "", "要確認")]
    sfx_spans = [s for s in job.spans if s.kind == "sfx" and s.speaker != "SKIP"]

    speaker_span_counts = dict(Counter(s.speaker for s in active_spans))
    speaker_chunk_counts = dict(Counter(c.speaker for c in job.chunks))

    if unresolved:
        errors.append(
            f"話者未確定（要確認）のspanが {len(unresolved)} 件残っています: "
            f"{[s.span_id for s in unresolved[:10]]}"
        )

    # Check chunk references and censorship leaks
    moaning_keys: set[tuple[str, str]] = set()
    normal_keys: set[tuple[str, str]] = set()
    for ch in job.chunks:
        if ch.span_id not in span_by_id:
            errors.append(f"chunk #{ch.chunk_index} が存在しない span #{ch.span_id} を参照しています。")
        if not ch.text.strip():
            errors.append(f"chunk #{ch.chunk_index} の合成テキストが空です。")
        if job.mode == "r18_strict":
            leaks = find_unregistered_censored_chars(ch.text)
            if leaks:
                errors.append(
                    f"chunk #{ch.chunk_index} (span #{ch.span_id}) に未置換の伏せ字が残っています: {leaks}"
                )
        key = (ch.speaker, ch.text)
        if ch.is_moaning:
            moaning_keys.add(key)
        else:
            normal_keys.add(key)

    conflicts = moaning_keys & normal_keys
    if conflicts:
        errors.append(f"話者×合成テキストの衝突が {len(conflicts)} 件あります。")

    # Check speaker definitions exist for active speakers
    for sp in speaker_chunk_counts:
        if job.speakers and sp not in job.speakers:
            warnings.append(f"話者 '{sp}' は speakers 定義に未登録です（既定設定で推論されます）。")

    return StructuralVerificationReport(
        verification_level="structural_only",
        passed=len(errors) == 0,
        span_count=len(job.spans),
        active_span_count=len(active_spans),
        skip_span_count=len(skip_spans),
        unresolved_speaker_count=len(unresolved),
        chunk_count=len(job.chunks),
        sfx_span_count=len(sfx_spans),
        speaker_span_counts=speaker_span_counts,
        speaker_chunk_counts=speaker_chunk_counts,
        cond1_count=int(job.stats.get("cond1_count", 0)),
        cond2_count=int(job.stats.get("cond2_count", 0)),
        cond2_only_count=int(job.stats.get("cond2_only_count", 0)),
        moaning_target_count=int(job.stats.get("moaning_target_count", 0)),
        conflict_count=len(conflicts),
        errors=errors,
        warnings=warnings,
    )


def select_content_verification_samples(
    records: list[ChunkAudioRecord],
    extra_chunk_indices: list[int] | None = None,
) -> list[ChunkAudioRecord]:
    """Select Section 8 representative samples: start, mid, end, all speakers, post-moaning, explicit."""
    if not records:
        return []
    picked_indices: set[int] = {0, len(records) // 2, len(records) - 1}

    seen_speakers: set[str] = set()
    for i, rec in enumerate(records):
        if rec.speaker not in seen_speakers:
            seen_speakers.add(rec.speaker)
            picked_indices.add(i)
        if rec.is_moaning and i + 1 < len(records):
            picked_indices.add(i + 1)

    if extra_chunk_indices:
        idx_map = {rec.chunk_index: i for i, rec in enumerate(records)}
        for ci in extra_chunk_indices:
            if ci in idx_map:
                picked_indices.add(idx_map[ci])

    return [records[i] for i in sorted(picked_indices)]


def run_content_verification(
    job: ScriptJob,
    records: list[ChunkAudioRecord],
    *,
    engine: BaseTTSEngine,
    preset_manager: PresetManager,
    setting_preset_manager: SettingPresetManager | None = None,
    extra_chunk_indices: list[int] | None = None,
) -> ContentVerificationReport:
    """Section 8 full verification: structural + independent sample hash regen + adjacent dup check."""
    structural = run_structural_verification(job)
    samples = select_content_verification_samples(records, extra_chunk_indices=extra_chunk_indices)
    chunk_by_index = {c.chunk_index: c for c in job.chunks}

    checked: list[SampleHashCheck] = []
    bad_chunks_by_speaker: dict[str, list[int]] = {}

    with tempfile.TemporaryDirectory(prefix="irodori_verify_") as tmpdir:
        tmp = Path(tmpdir)
        for rec in samples:
            spec = job.speakers.get(rec.speaker)
            fallback_spec = None
            if spec is None and setting_preset_manager is not None:
                sp_match = setting_preset_manager.resolve_preset(rec.speaker)
                if sp_match is not None:
                    fallback_spec = setting_preset_manager.to_speaker_spec(
                        sp_match, preset_manager, speaker_name=rec.speaker
                    )
            effective_spec = spec or fallback_spec

            preset = None
            if effective_spec is not None and effective_spec.preset_id:
                preset = preset_manager.resolve_speaker(effective_spec.preset_id)
            if (
                preset is None
                and effective_spec is not None
                and effective_spec.setting_preset_id
                and setting_preset_manager is not None
            ):
                sp_obj = setting_preset_manager.resolve_preset(effective_spec.setting_preset_id)
                if sp_obj and sp_obj.voice_preset_id:
                    preset = preset_manager.resolve_speaker(sp_obj.voice_preset_id)
            if preset is None:
                preset = preset_manager.resolve_speaker(rec.speaker)

            ref_latent = None
            ref_wavs = None
            if preset is not None:
                try:
                    ref_latent = preset_manager.ensure_latent(preset.preset_id, engine)
                except Exception:
                    ref_wavs = preset_manager.get_clip_paths(preset.preset_id)

            matched_chunk = chunk_by_index.get(rec.chunk_index)
            if matched_chunk is not None:
                opts = job.resolve_chunk_synth_options(matched_chunk, fallback_spec=fallback_spec)
                trunc = opts.truncation_factor
                dur_scale = opts.duration_scale
                num_steps = opts.num_steps
                cfg_text = opts.cfg_scale_text
                cfg_cap = opts.cfg_scale_caption
                cfg_spk = opts.cfg_scale_speaker
            else:
                trunc = (
                    effective_spec.truncation_factor
                    if (effective_spec is not None and effective_spec.truncation_factor is not None)
                    else job.truncation_factor
                )
                dur_scale = float(effective_spec.duration_scale) if effective_spec is not None else 1.0
                num_steps = (
                    int(effective_spec.num_steps)
                    if (effective_spec is not None and effective_spec.num_steps and effective_spec.num_steps > 0)
                    else None
                )
                cfg_text = float(effective_spec.cfg_scale_text) if effective_spec is not None else 3.0
                cfg_cap = float(effective_spec.cfg_scale_caption) if effective_spec is not None else 3.0
                cfg_spk = float(effective_spec.cfg_scale_speaker) if effective_spec is not None else 5.0

            regen_wav = tmp / f"regen_{rec.chunk_index:04d}.wav"
            engine.synthesize(
                SynthesizeParams(
                    text=rec.synthesis_text,
                    caption=rec.effective_caption,
                    ref_latent=ref_latent,
                    ref_wavs=ref_wavs,
                    no_ref=(ref_latent is None and not ref_wavs),
                    seed=rec.seed,
                    truncation_factor=trunc,
                    duration_scale=dur_scale,
                    num_steps=num_steps,
                    cfg_scale_text=cfg_text,
                    cfg_scale_caption=cfg_cap,
                    cfg_scale_speaker=cfg_spk,
                ),
                regen_wav,
            )
            regen_hash = compute_pcm_sha256(regen_wav)
            matched = regen_hash == rec.pcm_sha256
            checked.append(
                SampleHashCheck(
                    chunk_index=rec.chunk_index,
                    speaker=rec.speaker,
                    expected_hash=rec.pcm_sha256,
                    regenerated_hash=regen_hash,
                    matched=matched,
                )
            )
            if not matched:
                bad_chunks_by_speaker.setdefault(rec.speaker, []).append(rec.chunk_index)

    # Adjacent different-text identical-audio detection
    adjacent_dups: list[AdjacentDuplicateIssue] = []
    for a, b in zip(records, records[1:], strict=False):
        if a.synthesis_text != b.synthesis_text and a.pcm_sha256 == b.pcm_sha256:
            adjacent_dups.append(
                AdjacentDuplicateIssue(
                    chunk_index_a=a.chunk_index,
                    chunk_index_b=b.chunk_index,
                    speaker=b.speaker,
                    text_a=a.synthesis_text,
                    text_b=b.synthesis_text,
                    shared_hash=a.pcm_sha256,
                )
            )
            bad_chunks_by_speaker.setdefault(b.speaker, []).append(b.chunk_index)

    # Section 8 rebuild range: speaker's first bad chunk -> speaker's last chunk
    last_chunk_by_speaker: dict[str, int] = {}
    for rec in records:
        last_chunk_by_speaker[rec.speaker] = max(
            last_chunk_by_speaker.get(rec.speaker, rec.chunk_index),
            rec.chunk_index,
        )

    rebuild_ranges: dict[str, tuple[int, int]] = {}
    for sp, bad_list in bad_chunks_by_speaker.items():
        rebuild_ranges[sp] = (min(bad_list), last_chunk_by_speaker[sp])

    passed = (
        structural.passed
        and all(c.matched for c in checked)
        and len(adjacent_dups) == 0
    )
    return ContentVerificationReport(
        verification_level="structural_and_content",
        passed=passed,
        structural=structural,
        checked_samples=checked,
        adjacent_duplicates=adjacent_dups,
        rebuild_ranges_by_speaker=rebuild_ranges,
    )
