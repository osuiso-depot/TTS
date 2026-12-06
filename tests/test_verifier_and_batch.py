"""End-to-end tests for audio I/O, idempotent batch synthesis, Section 8 content verification, and CLI."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

from irodori_studio.audio_io import DEFAULT_SAMPLE_RATE, convert_audio, write_wav_float32
from irodori_studio.batch_runner import run_oneshot, run_script_batch, verify_batch_contents
from irodori_studio.drive_storage import ensure_layout, load_user_dictionaries
from irodori_studio.preset_manager import PresetManager
from irodori_studio.script_spec.cli import main as cli_main
from irodori_studio.script_spec.extractor import extract_novel_to_job
from irodori_studio.script_spec.moaning_rules import apply_moaning_rules
from irodori_studio.script_spec.schema import SpeakerSpec
from irodori_studio.tts_engine import MockTTSEngine


def _setup_workspace(tmp_path: Path):
    layout = ensure_layout(tmp_path / "IrodoriTTS")
    # Create one synthetic reference clip preset
    ref_wav = tmp_path / "sample_ref.wav"
    t = np.linspace(0, 1.0, DEFAULT_SAMPLE_RATE, endpoint=False, dtype=np.float32)
    write_wav_float32(ref_wav, 0.2 * np.sin(2 * np.pi * 440.0 * t), DEFAULT_SAMPLE_RATE)

    pm = PresetManager(layout.presets)
    preset = pm.create_custom_preset(
        speaker_name="綾",
        game_title="TestGame",
        audio_files=[ref_wav],
        normal_caption="通常キャプション",
        moaning_caption="喘ぎキャプション",
    )
    engine = MockTTSEngine(profile_choice="auto")
    dicts = load_user_dictionaries(layout.config)
    return layout, pm, preset, engine, dicts


def test_oneshot_wav_and_ffmpeg_conversion(tmp_path: Path) -> None:
    layout, pm, preset, engine, dicts = _setup_workspace(tmp_path)
    res = run_oneshot(
        text="おはよう♡ 今日はいい天気だね",
        preset_id=preset.preset_id,
        style_name="通常",
        export_format="wav",
        engine=engine,
        preset_manager=pm,
        layout=layout,
        dicts=dicts,
    )
    assert res.audio_path.is_file()
    assert "♡" not in res.synthesis_text
    assert res.duration_sec > 0.2
    # Latent should now be cached on Drive
    assert pm.has_valid_latent(preset.preset_id, engine.codec_repo)

    if shutil.which("ffmpeg"):
        mp3_path = convert_audio(res.wav_path, "mp3")
        ogg_path = convert_audio(res.wav_path, "ogg")
        assert mp3_path.is_file() and mp3_path.stat().st_size > 100
        assert ogg_path.is_file() and ogg_path.stat().st_size > 100


def test_batch_idempotency_zip_and_section8_verification(tmp_path: Path) -> None:
    layout, pm, preset, engine, _dicts = _setup_workspace(tmp_path)
    novel = (
        "「こんにちは、テスト開始だよ」\n"
        "「……あっ、はぁ……やめて」\n"
        "「これで終わりだね」\n"
    )
    speakers = {
        preset.display_name: SpeakerSpec(
            name=preset.display_name,
            preset_id=preset.preset_id,
            normal_caption=preset.normal_caption,
            moaning_caption=preset.moaning_caption,
        )
    }
    job = extract_novel_to_job(
        novel,
        project_name="batch_e2e",
        mode="r18_strict",
        speakers=speakers,
        default_speaker=preset.display_name,
        auto_assign_default_speaker=True,
    )
    apply_moaning_rules(job, cond1_span_ids=[2], moaning_lexicon=[], dry_run=False)

    # First run generates all 3 chunks
    run1 = run_script_batch(
        job=job,
        export_format="wav",
        engine=engine,
        preset_manager=pm,
        layout=layout,
    )
    assert run1.generated_count == 3
    assert run1.reused_count == 0
    assert run1.merged_audio_path.is_file()
    assert run1.zip_path.is_file()

    # Check ZIP contents
    with zipfile.ZipFile(run1.zip_path) as zf:
        names = zf.namelist()
        assert "manifest.json" in names
        assert "manifest.csv" in names
        assert any(n.startswith("00_") for n in names)
        assert len([n for n in names if n.startswith("chunks/")]) == 3

    # Second run is 100% idempotent (reuses cache)
    run2 = run_script_batch(
        job=job,
        export_format="wav",
        engine=engine,
        preset_manager=pm,
        layout=layout,
    )
    assert run2.generated_count == 0
    assert run2.reused_count == 3

    # Force-regenerate chunk #2 only
    run3 = run_script_batch(
        job=job,
        export_format="wav",
        engine=engine,
        preset_manager=pm,
        layout=layout,
        force_regenerate_chunks={2},
    )
    assert run3.generated_count == 1
    assert run3.reused_count == 2

    # Section 8 Content Verification passes on clean outputs
    ver_ok = verify_batch_contents(
        job=job,
        records=run3.records,
        engine=engine,
        preset_manager=pm,
    )
    assert ver_ok.passed is True
    assert ver_ok.verification_level == "structural_and_content"
    assert len(ver_ok.checked_samples) >= 3
    assert ver_ok.adjacent_duplicates == []

    # Tamper record #1 hash -> content verification detects mismatch & computes rebuild range
    tampered = list(run3.records)
    bad_rec = tampered[0]
    tampered[0] = type(bad_rec)(**{**bad_rec.__dict__, "pcm_sha256": "0" * 64})
    ver_fail = verify_batch_contents(
        job=job,
        records=tampered,
        engine=engine,
        preset_manager=pm,
    )
    assert ver_fail.passed is False
    assert ver_fail.rebuild_ranges_by_speaker[preset.display_name] == (1, 3)


def test_irodori_muse_cli_workflow(tmp_path: Path) -> None:
    layout, _pm, preset, _, _ = _setup_workspace(tmp_path)
    novel_file = tmp_path / "story.txt"
    novel_file.write_text("「おはよう」\n「……あっ、やめて」\n", encoding="utf-8")
    job_file = tmp_path / "job.json"
    speakers_file = tmp_path / "speakers.json"
    cond1_file = tmp_path / "cond1.json"

    assert (
        cli_main(
            [
                "extract",
                "--novel",
                str(novel_file),
                "--presets-dir",
                str(layout.presets),
                "--config-dir",
                str(layout.config),
                "--default-speaker",
                preset.display_name,
                "--out",
                str(job_file),
            ]
        )
        == 0
    )

    speakers_file.write_text(
        json.dumps({"1": preset.display_name, "2": preset.display_name}, ensure_ascii=False),
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "apply-speakers",
                "--job",
                str(job_file),
                "--speakers-json",
                str(speakers_file),
                "--config-dir",
                str(layout.config),
            ]
        )
        == 0
    )

    cond1_file.write_text(json.dumps([2]), encoding="utf-8")
    assert (
        cli_main(
            [
                "apply-moaning",
                "--job",
                str(job_file),
                "--cond1-json",
                str(cond1_file),
                "--config-dir",
                str(layout.config),
                "--dry-run",
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "apply-moaning",
                "--job",
                str(job_file),
                "--cond1-json",
                str(cond1_file),
                "--config-dir",
                str(layout.config),
                "--backup-dir",
                str(tmp_path / "backups"),
            ]
        )
        == 0
    )
    assert cli_main(["verify", "--job", str(job_file)]) == 0
