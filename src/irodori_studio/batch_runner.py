"""Orchestrator for one-shot synthesis and idempotent novel/script batch synthesis."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .audio_io import (
    AudioFormat,
    ChunkAudioRecord,
    compute_pcm_sha256,
    concat_audio_with_gaps,
    convert_audio,
    get_audio_duration,
    package_batch_zip,
)
from .drive_storage import (
    DriveLayout,
    UserDictionaries,
    compute_chunk_cache_key,
    get_batch_project_dir,
)
from .preset_manager import PresetManager, VoicePreset
from .script_spec.schema import ScriptJob
from .script_spec.transforms import (
    apply_moaning_pattern_c,
    apply_oho_hybrid_pattern,
    apply_provisional_transforms,
    apply_replacement_table,
    find_unregistered_censored_chars,
)
from .script_spec.verifier import (
    ContentVerificationReport,
    run_content_verification,
    run_structural_verification,
)
from .setting_preset_manager import SettingPresetManager
from .tts_engine import BaseTTSEngine, SynthesizeParams


@dataclass
class OneShotResult:
    """Result returned by run_oneshot."""

    audio_path: Path
    wav_path: Path
    synthesis_text: str
    effective_caption: str
    duration_sec: float
    used_seed: int
    elapsed_sec: float
    warnings: list[str] = field(default_factory=list)
    effective_voice_caption: str = ""
    effective_style_caption: str = ""


@dataclass
class BatchRunResult:
    """Result returned by run_script_batch."""

    project_dir: Path
    merged_audio_path: Path
    merged_wav_path: Path
    zip_path: Path
    records: list[ChunkAudioRecord]
    reused_count: int
    generated_count: int
    total_duration_sec: float
    elapsed_sec: float
    structural_report_md: str


def _resolve_preset_reference(
    preset: VoicePreset | None,
    preset_manager: PresetManager,
    engine: BaseTTSEngine,
) -> tuple[Path | None, list[Path] | None, str]:
    """Return (ref_latent, ref_wavs, fingerprint) for a preset, caching DACVAE latent on Drive."""
    if preset is None:
        return None, None, "no_ref"
    fingerprint = f"{preset.preset_id}:{preset_manager.compute_clips_fingerprint(preset.preset_id)}"
    try:
        latent = preset_manager.ensure_latent(preset.preset_id, engine)
        return latent, None, fingerprint
    except Exception:
        clips = preset_manager.get_clip_paths(preset.preset_id)
        return None, clips or None, fingerprint


def _apply_v5_style_tags(
    text: str,
    *,
    prefix_tag: str = "",
    suffix_tag: str = "",
    wrap_scope_tag: str = "",
) -> str:
    """Apply v5 inline/scoped tags cleanly without duplicating existing tags."""
    out = text.strip()
    ptag = prefix_tag.strip()
    stag = suffix_tag.strip()
    wtag = wrap_scope_tag.strip().strip("<>")

    if ptag and not out.startswith("[") and not out.startswith(f"<{wtag}>"):
        out = f"{ptag}{out}"
    if stag and not out.endswith("]") and not out.endswith(f"</{wtag}>"):
        out = f"{out}{stag}"
    if wtag:
        open_tok = f"<{wtag}>"
        close_tok = f"</{wtag}>"
        if not (out.startswith(open_tok) and out.endswith(close_tok)):
            out = f"{open_tok}{out}{close_tok}"
    return out


def run_oneshot(
    *,
    text: str,
    preset_id: str | None,
    style_name: str,
    export_format: AudioFormat,
    engine: BaseTTSEngine,
    preset_manager: PresetManager,
    layout: DriveLayout,
    dicts: UserDictionaries,
    apply_note_transforms: bool = True,
    seed: int = 42,
    truncation_factor: float | None = 0.85,
    duration_scale: float = 1.0,
    num_steps: int | None = None,
    cfg_scale_text: float = 3.0,
    cfg_scale_caption: float | None = None,
    cfg_scale_voice: float = 3.0,
    cfg_scale_style: float = 5.0,
    cfg_scale_tag: float = 5.0,
    cfg_scale_speaker: float = 5.0,
    caption_override: str = "",
    voice_caption_override: str = "",
    style_caption_override: str = "",
    setting_preset_id: str | None = None,
    setting_preset_manager: SettingPresetManager | None = None,
) -> OneShotResult:
    """Synthesize a single utterance with optional setting/style preset and v5 tags/captions."""
    raw_text = text.strip()
    if not raw_text:
        raise ValueError("読み上げるテキストを入力してください。")

    setting_preset = (
        setting_preset_manager.resolve_preset(setting_preset_id)
        if (setting_preset_manager is not None and setting_preset_id)
        else None
    )
    effective_voice_id = preset_id or (setting_preset.voice_preset_id if setting_preset else None)
    preset = preset_manager.resolve_speaker(effective_voice_id) if effective_voice_id else None
    style_presets = dicts.caption_presets.get("oneshot_style_presets", {})
    style_cfg = style_presets.get(style_name, {}) if isinstance(style_presets, dict) else {}

    warnings: list[str] = []
    preserve_expressive = bool(style_cfg.get("preserve_expressive_marks", False))
    synth_text = raw_text
    if apply_note_transforms:
        if preserve_expressive:
            synth_text = apply_replacement_table(raw_text, dicts.replacement_table)
            unreg = find_unregistered_censored_chars(synth_text)
            if unreg:
                warnings.append(f"未登録の伏せ字が残っています: {', '.join(unreg)}")
        else:
            prov = apply_provisional_transforms(
                raw_text,
                is_sfx_span=False,
                replacement_table=dicts.replacement_table,
                ignore_symbols=dicts.ignore_symbols,
                max_chunk_len=240,
            )
            synth_text = "".join(prov.chunks) or raw_text
            if prov.unregistered_censored:
                warnings.append(
                    f"未登録の伏せ字が残っています: {', '.join(prov.unregistered_censored)}"
                )

    mode = str(style_cfg.get("mode", "normal"))
    pattern_mode = str(style_cfg.get("pattern_mode", ""))

    if pattern_mode == "v5_tag":
        synth_text = _apply_v5_style_tags(
            synth_text,
            prefix_tag=str(style_cfg.get("prefix_tag", "")),
            suffix_tag=str(style_cfg.get("suffix_tag", "")),
            wrap_scope_tag=str(style_cfg.get("wrap_scope_tag", "")),
        )
    elif pattern_mode == "raw":
        pass
    elif pattern_mode == "oho_hybrid":
        synth_text = apply_oho_hybrid_pattern(synth_text)
    elif pattern_mode == "moaning_c":
        synth_text = apply_moaning_pattern_c(synth_text)
    else:
        prefix_emoji = str(style_cfg.get("prefix_emoji", ""))
        suffix_emoji = str(style_cfg.get("suffix_emoji", ""))
        if prefix_emoji and not synth_text.startswith(prefix_emoji):
            synth_text = f"{prefix_emoji}{synth_text}"
        if suffix_emoji and not synth_text.endswith(suffix_emoji):
            synth_text = f"{synth_text}{suffix_emoji}"

    is_moan_like = mode in ("moaning", "oho")
    explicit_style = (style_caption_override or caption_override).strip()
    if explicit_style:
        effective_style = explicit_style
    elif str(style_cfg.get("caption_override", "")).strip():
        effective_style = str(style_cfg["caption_override"]).strip()
    elif setting_preset is not None:
        sp_cap = setting_preset.moaning_caption if is_moan_like else setting_preset.normal_caption
        if sp_cap.strip():
            effective_style = sp_cap.strip()
        elif preset is not None:
            effective_style = preset.moaning_caption if is_moan_like else preset.normal_caption
        else:
            effective_style = str(dicts.caption_presets.get("default_normal_caption", ""))
    elif preset is not None:
        effective_style = preset.moaning_caption if is_moan_like else preset.normal_caption
    else:
        effective_style = str(dicts.caption_presets.get("default_normal_caption", ""))

    ref_latent, ref_wavs, _ = _resolve_preset_reference(preset, preset_manager, engine)
    has_ref = bool(ref_latent is not None or ref_wavs)

    raw_voice_cap = voice_caption_override.strip()
    if not raw_voice_cap and setting_preset is not None:
        raw_voice_cap = getattr(setting_preset, "voice_caption", "").strip()
    if has_ref:
        if voice_caption_override.strip():
            warnings.append(
                "v5仕様により参照音声と Voice caption は併用できないため、参照音声を優先し Voice caption はスキップしました。"
            )
        effective_voice = ""
    else:
        effective_voice = raw_voice_cap or str(dicts.caption_presets.get("default_voice_caption", ""))

    eff_cfg_style = (
        float(cfg_scale_caption)
        if (cfg_scale_caption is not None and abs(float(cfg_scale_style) - 5.0) < 1e-6)
        else float(cfg_scale_style)
    )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = setting_preset.setting_id if setting_preset else (preset.preset_id if preset else "noref")
    out_wav = layout.oneshot_outputs / f"{ts}_{tag}_s{int(seed)}.wav"

    synth_out = engine.synthesize(
        SynthesizeParams(
            text=synth_text,
            caption=effective_style,
            voice_caption=effective_voice or None,
            style_caption=effective_style or None,
            ref_latent=ref_latent,
            ref_wavs=ref_wavs,
            no_ref=(not has_ref),
            seed=int(seed),
            truncation_factor=truncation_factor,
            num_steps=num_steps if (num_steps and num_steps > 0) else None,
            duration_scale=duration_scale,
            cfg_scale_text=cfg_scale_text,
            cfg_scale_voice=cfg_scale_voice,
            cfg_scale_style=eff_cfg_style,
            cfg_scale_tag=cfg_scale_tag,
            cfg_scale_speaker=cfg_scale_speaker,
        ),
        out_wav,
    )

    final_audio = convert_audio(synth_out.wav_path, export_format)
    return OneShotResult(
        audio_path=final_audio,
        wav_path=synth_out.wav_path,
        synthesis_text=synth_text,
        effective_caption=effective_style,
        effective_voice_caption=effective_voice,
        effective_style_caption=effective_style,
        duration_sec=synth_out.duration_sec,
        used_seed=synth_out.used_seed,
        elapsed_sec=synth_out.elapsed_sec,
        warnings=warnings,
    )


def run_script_batch(
    *,
    job: ScriptJob,
    export_format: AudioFormat,
    engine: BaseTTSEngine,
    preset_manager: PresetManager,
    layout: DriveLayout,
    setting_preset_manager: SettingPresetManager | None = None,
    force_regenerate_chunks: set[int] | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> BatchRunResult:
    """Idempotent chunk-by-chunk novel batch generation with Drive caching, gap merge, and ZIP export."""
    if not job.chunks:
        raise ValueError("生成対象のチャンクが0件です。先に台本を抽出または読み込んでください。")

    structural = run_structural_verification(job)
    if not structural.passed and job.mode == "r18_strict":
        raise ValueError(
            "R18厳格モードの構造照合に失敗しました。エラーを解消してから生成してください:\n"
            + "\n".join(structural.errors)
        )

    t0 = time.perf_counter()
    project_dir = get_batch_project_dir(layout, job.project_name)
    chunks_dir = project_dir / "chunks"
    job.save_json(project_dir / "script_job.json")

    force_set = force_regenerate_chunks or set()
    records: list[ChunkAudioRecord] = []
    reused_count = 0
    generated_count = 0
    total = len(job.chunks)

    # Cache speaker -> (preset, latent, wavs, fp) during this batch
    ref_cache: dict[str, tuple[Path | None, list[Path] | None, str]] = {}

    for i, chunk in enumerate(job.chunks, start=1):
        spec = job.speakers.get(chunk.speaker)
        fallback_spec = None
        if spec is None and setting_preset_manager is not None:
            sp_match = setting_preset_manager.resolve_preset(chunk.speaker)
            if sp_match is not None:
                fallback_spec = setting_preset_manager.to_speaker_spec(
                    sp_match, preset_manager, speaker_name=chunk.speaker
                )
        effective_spec = spec or fallback_spec
        opts = job.resolve_chunk_synth_options(chunk, fallback_spec=fallback_spec)

        if chunk.speaker not in ref_cache:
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
                preset = preset_manager.resolve_speaker(chunk.speaker)
            ref_cache[chunk.speaker] = _resolve_preset_reference(preset, preset_manager, engine)

        ref_latent, ref_wavs, ref_fp = ref_cache[chunk.speaker]
        cache_key = compute_chunk_cache_key(
            speaker=chunk.speaker,
            text=chunk.text,
            caption=opts.caption,
            seed=opts.seed,
            truncation_factor=opts.truncation_factor,
            checkpoint=engine.checkpoint_id,
            ref_fingerprint=ref_fp,
            duration_scale=opts.duration_scale,
            num_steps=opts.num_steps,
            cfg_scale_text=opts.cfg_scale_text,
            cfg_scale_caption=opts.cfg_scale_caption,
            cfg_scale_speaker=opts.cfg_scale_speaker,
        )
        wav_path = chunks_dir / f"{chunk.chunk_index:04d}_{cache_key}.wav"

        if chunk.chunk_index in force_set and wav_path.exists():
            wav_path.unlink()

        if wav_path.is_file():
            reused_count += 1
            if progress_cb:
                progress_cb(i, total, f"[{i}/{total}] キャッシュ再利用: {chunk.speaker}")
        else:
            if progress_cb:
                progress_cb(i, total, f"[{i}/{total}] 生成中: {chunk.speaker} | {chunk.text[:24]}")
            engine.synthesize(
                SynthesizeParams(
                    text=chunk.text,
                    caption=opts.caption,
                    ref_latent=ref_latent,
                    ref_wavs=ref_wavs,
                    no_ref=(ref_latent is None and not ref_wavs),
                    seed=opts.seed,
                    truncation_factor=opts.truncation_factor,
                    duration_scale=opts.duration_scale,
                    num_steps=opts.num_steps,
                    cfg_scale_text=opts.cfg_scale_text,
                    cfg_scale_caption=opts.cfg_scale_caption,
                    cfg_scale_speaker=opts.cfg_scale_speaker,
                ),
                wav_path,
            )
            generated_count += 1

        dur = get_audio_duration(wav_path)
        pcm_hash = compute_pcm_sha256(wav_path)
        records.append(
            ChunkAudioRecord(
                chunk_index=chunk.chunk_index,
                span_id=chunk.span_id,
                speaker=chunk.speaker,
                kind=chunk.kind,
                is_moaning=chunk.is_moaning,
                display_text=chunk.display_text,
                synthesis_text=chunk.text,
                effective_caption=opts.caption,
                seed=opts.seed,
                gap_after=chunk.gap_after,
                wav_path=wav_path,
                duration_sec=dur,
                pcm_sha256=pcm_hash,
            )
        )

    merged_wav = project_dir / f"{job.project_name}_merged.wav"
    _, total_dur = concat_audio_with_gaps(
        [(r.wav_path, r.gap_after) for r in records],
        merged_wav,
    )
    merged_audio = convert_audio(merged_wav, export_format)

    zip_path = package_batch_zip(
        project_name=job.project_name,
        records=records,
        merged_audio_path=merged_audio,
        output_zip_path=project_dir / f"{job.project_name}_assets_{export_format}.zip",
        export_format=export_format,
        extra_metadata={
            "checkpoint": engine.checkpoint_id,
            "mode": job.mode,
            "truncation_factor": job.truncation_factor,
            "reused_chunks": reused_count,
            "generated_chunks": generated_count,
        },
    )

    # Save batch summary manifest for later inspection/resume
    (project_dir / "last_run.json").write_text(
        json.dumps(
            {
                "project_name": job.project_name,
                "checkpoint": engine.checkpoint_id,
                "merged_audio": str(merged_audio),
                "zip_path": str(zip_path),
                "reused_count": reused_count,
                "generated_count": generated_count,
                "total_duration_sec": round(total_dur, 3),
                "records": [
                    {
                        "chunk_index": r.chunk_index,
                        "span_id": r.span_id,
                        "speaker": r.speaker,
                        "kind": r.kind,
                        "is_moaning": r.is_moaning,
                        "synthesis_text": r.synthesis_text,
                        "wav_path": str(r.wav_path),
                        "pcm_sha256": r.pcm_sha256,
                    }
                    for r in records
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return BatchRunResult(
        project_dir=project_dir,
        merged_audio_path=merged_audio,
        merged_wav_path=merged_wav,
        zip_path=zip_path,
        records=records,
        reused_count=reused_count,
        generated_count=generated_count,
        total_duration_sec=total_dur,
        elapsed_sec=time.perf_counter() - t0,
        structural_report_md=structural.to_markdown(),
    )


def verify_batch_contents(
    *,
    job: ScriptJob,
    records: list[ChunkAudioRecord],
    engine: BaseTTSEngine,
    preset_manager: PresetManager,
    setting_preset_manager: SettingPresetManager | None = None,
    extra_chunk_indices: list[int] | None = None,
) -> ContentVerificationReport:
    """Wrapper invoking Section 8 structural + independent sample content verification."""
    return run_content_verification(
        job,
        records,
        engine=engine,
        preset_manager=preset_manager,
        setting_preset_manager=setting_preset_manager,
        extra_chunk_indices=extra_chunk_indices,
    )
