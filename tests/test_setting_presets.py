"""Comprehensive tests for SettingPreset management, one-shot/batch integration, and Gradio UI flows."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from gradio_client import Client

from irodori_studio.audio_io import DEFAULT_SAMPLE_RATE, write_wav_float32
from irodori_studio.batch_runner import run_oneshot, run_script_batch, verify_batch_contents
from irodori_studio.drive_storage import (
    compute_chunk_cache_key,
    ensure_layout,
    load_user_dictionaries,
)
from irodori_studio.preset_manager import PresetManager, VoicePreset
from irodori_studio.script_spec.cli import main as cli_main
from irodori_studio.script_spec.extractor import extract_novel_to_job
from irodori_studio.script_spec.moaning_rules import apply_moaning_rules
from irodori_studio.script_spec.schema import ScriptJob
from irodori_studio.setting_preset_manager import (
    SETTING_REF_PREFIX,
    VOICE_REF_PREFIX,
    SettingPresetManager,
    resolve_unified_speaker_ref,
    unified_speaker_choices,
)
from irodori_studio.tts_engine import MockTTSEngine
from irodori_studio.ui.gradio_app import build_allowed_paths, build_studio_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sample_wav(path: Path, freq: float = 440.0) -> Path:
    t = np.linspace(0, 0.5, DEFAULT_SAMPLE_RATE // 2, endpoint=False, dtype=np.float32)
    return write_wav_float32(path, 0.2 * np.sin(2 * np.pi * freq * t), DEFAULT_SAMPLE_RATE)


def test_voice_preset_legacy_load_and_base_template_update(tmp_path: Path) -> None:
    """Existing preset.json without new template fields loads with defaults and supports updating them."""
    layout = ensure_layout(tmp_path / "IrodoriTTS")
    legacy_dir = layout.presets / "legacy_char"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "preset.json").write_text(
        json.dumps(
            {
                "preset_id": "legacy_char",
                "display_name": "[Legacy] 聖",
                "game_title": "Legacy",
                "speaker_name": "聖",
                "clips": [],
                "normal_caption": "落ち着いた声",
                "moaning_caption": "喘ぐ声",
                "default_seed": 77,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    pm = PresetManager(layout.presets)
    vp = pm.get_preset("legacy_char")
    assert isinstance(vp, VoicePreset)
    assert vp.default_seed == 77
    assert vp.truncation_factor == 0.85
    assert vp.duration_scale == 1.0
    assert vp.num_steps == 0
    assert vp.cfg_scale_text == 3.0
    assert vp.cfg_scale_caption == 3.0
    assert vp.cfg_scale_speaker == 5.0

    pm.update_preset(
        "legacy_char",
        truncation_factor=0.75,
        duration_scale=1.15,
        num_steps=16,
        cfg_scale_text=3.5,
        cfg_scale_caption=4.0,
        cfg_scale_speaker=6.5,
    )
    pm2 = PresetManager(layout.presets)
    reloaded = pm2.get_preset("legacy_char")
    assert reloaded.truncation_factor == 0.75
    assert reloaded.duration_scale == 1.15
    assert reloaded.num_steps == 16
    assert reloaded.cfg_scale_text == 3.5
    assert reloaded.cfg_scale_caption == 4.0
    assert reloaded.cfg_scale_speaker == 6.5


def test_setting_preset_manager_crud_nested_discovery_and_unified_resolution(tmp_path: Path) -> None:
    layout = ensure_layout(tmp_path / "IrodoriTTS")
    wav_a = _make_sample_wav(tmp_path / "a.wav", 440.0)
    pm = PresetManager(layout.presets)
    vp = pm.create_custom_preset(
        speaker_name="聖",
        game_title="Amakano",
        audio_files=[wav_a],
        normal_caption="ベース通常",
        moaning_caption="ベース喘ぎ",
        default_seed=101,
    )
    pm.update_preset(vp.preset_id, duration_scale=1.05, cfg_scale_speaker=5.5)

    spm = SettingPresetManager(layout.setting_presets)

    # Create from base VoicePreset template
    from_base = spm.create_from_voice_preset(vp, display_name="オリキャラ_桜", notes="お姉さん設定")
    assert from_base.voice_preset_id == vp.preset_id
    assert from_base.seed == 101
    assert from_base.duration_scale == 1.05
    assert from_base.cfg_scale_speaker == 5.5
    assert from_base.normal_caption == "ベース通常"
    assert from_base.moaning_caption == "ベース喘ぎ"

    # Upsert overwrite by same display_name
    updated, created = spm.upsert_preset(
        display_name="オリキャラ_桜",
        voice_preset_id=vp.preset_id,
        style_name="囁き（耳元）",
        apply_note_transforms=False,
        normal_caption="お姉さんの落ち着いた声",
        moaning_caption="お姉さんの艶っぽい喘ぎ声",
        caption_override="耳元で囁くお姉さんの声",
        seed=202,
        truncation_factor=0.80,
        duration_scale=1.20,
        num_steps=20,
        cfg_scale_text=3.5,
        cfg_scale_caption=4.5,
        cfg_scale_speaker=6.0,
        notes="微調整済み",
        overwrite_same_name=True,
        voice_preset_manager=pm,
    )
    assert created is False
    assert updated.setting_id == from_base.setting_id
    assert updated.duration_scale == 1.20
    assert updated.num_steps == 20
    assert updated.apply_note_transforms is False

    # Nested Drive upload discovery (setting_presets/nested/extra.json)
    nested_dir = layout.setting_presets / "nested"
    nested_dir.mkdir(parents=True)
    (nested_dir / "nested_char.json").write_text(
        json.dumps(
            {
                "setting_id": "nested_char",
                "display_name": "ネストキャラ",
                "voice_preset_id": vp.preset_id,
                "duration_scale": 0.9,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    spm.reload()
    assert len(spm.list_presets()) == 2
    assert spm.resolve_preset("ネストキャラ") is not None

    # Unified choices & resolution
    choices = unified_speaker_choices(pm, spm)
    values = [v for _, v in choices]
    assert f"{SETTING_REF_PREFIX}{updated.setting_id}" in values
    assert f"{VOICE_REF_PREFIX}{vp.preset_id}" in values

    res_sp = resolve_unified_speaker_ref(f"{SETTING_REF_PREFIX}{updated.setting_id}", pm, spm)
    assert res_sp is not None
    sp_name, sp_spec = res_sp
    assert sp_name == "オリキャラ_桜"
    assert sp_spec.preset_id == vp.preset_id
    assert sp_spec.setting_preset_id == updated.setting_id
    assert sp_spec.duration_scale == 1.20
    assert sp_spec.num_steps == 20
    assert sp_spec.cfg_scale_speaker == 6.0
    assert sp_spec.normal_caption == "お姉さんの落ち着いた声"
    assert sp_spec.moaning_caption == "お姉さんの艶っぽい喘ぎ声"

    # Delete setting preset
    assert spm.delete_preset("nested_char") is True
    assert spm.resolve_preset("nested_char") is None
    assert len(spm.list_presets()) == 1


def test_oneshot_and_batch_apply_setting_preset_params_and_cache_invalidation(tmp_path: Path) -> None:
    """SettingPreset params affect oneshot, batch synthesis, cache keys, and pass Section 8 verification."""
    layout = ensure_layout(tmp_path / "IrodoriTTS", template_dir=REPO_ROOT / "config_templates")
    wav_a = _make_sample_wav(tmp_path / "a.wav", 440.0)
    wav_b = _make_sample_wav(tmp_path / "b.wav", 660.0)

    pm = PresetManager(layout.presets)
    vp_a = pm.create_custom_preset(speaker_name="声A", game_title="Base", audio_files=[wav_a])
    vp_b = pm.create_custom_preset(speaker_name="声B", game_title="Base", audio_files=[wav_b])
    spm = SettingPresetManager(layout.setting_presets)
    sp, _ = spm.upsert_preset(
        display_name="オリキャラ_楓",
        voice_preset_id=vp_b.preset_id,
        normal_caption="楓の通常キャプション",
        moaning_caption="楓の喘ぎキャプション",
        seed=777,
        truncation_factor=0.75,
        duration_scale=1.25,
        num_steps=18,
        cfg_scale_text=3.5,
        cfg_scale_caption=4.0,
        cfg_scale_speaker=6.5,
        voice_preset_manager=pm,
    )

    engine = MockTTSEngine(profile_choice="auto")
    dicts = load_user_dictionaries(layout.config)

    # 1. One-shot caption precedence: SettingPreset caption used when caption_override is empty
    os_normal = run_oneshot(
        text="おはよう",
        preset_id=None,
        style_name="通常",
        export_format="wav",
        engine=engine,
        preset_manager=pm,
        layout=layout,
        dicts=dicts,
        setting_preset_id=sp.setting_id,
        setting_preset_manager=spm,
        duration_scale=sp.duration_scale,
        seed=sp.seed,
    )
    assert os_normal.effective_caption == "楓の通常キャプション"

    os_moan = run_oneshot(
        text="あっ、やめて",
        preset_id=vp_b.preset_id,
        style_name="喘ぎ（v5タグ）",
        export_format="wav",
        engine=engine,
        preset_manager=pm,
        layout=layout,
        dicts=dicts,
        setting_preset_id=sp.setting_id,
        setting_preset_manager=spm,
        seed=sp.seed,
    )
    assert "[breathy, panting, aroused]" in os_moan.synthesis_text
    assert "[soft exhale]" in os_moan.synthesis_text

    # Voice Design (no reference audio) uses voice_caption + style_caption
    os_design = run_oneshot(
        text="こんにちは",
        preset_id=None,
        style_name="通常",
        export_format="wav",
        engine=engine,
        preset_manager=pm,
        layout=layout,
        dicts=dicts,
        voice_caption_override="明るい若い女性の声。",
        style_caption_override="元気に話す。",
    )
    assert os_design.effective_voice_caption == "明るい若い女性の声。"
    assert os_design.effective_style_caption == "元気に話す。"
    assert "[calm, natural]" in os_design.synthesis_text

    # 2. Cache key backward compatibility vs custom parameter busting
    key_legacy_default = compute_chunk_cache_key(
        speaker="s",
        text="hello",
        caption="cap",
        seed=42,
        truncation_factor=0.85,
        checkpoint="ckpt",
    )
    key_explicit_default = compute_chunk_cache_key(
        speaker="s",
        text="hello",
        caption="cap",
        seed=42,
        truncation_factor=0.85,
        checkpoint="ckpt",
        duration_scale=1.0,
        num_steps=None,
        cfg_scale_text=3.0,
        cfg_scale_caption=3.0,
        cfg_scale_speaker=5.0,
    )
    assert key_legacy_default == key_explicit_default

    key_fast = compute_chunk_cache_key(
        speaker="s",
        text="hello",
        caption="cap",
        seed=42,
        truncation_factor=0.85,
        checkpoint="ckpt",
        duration_scale=1.25,
    )
    assert key_fast != key_legacy_default

    # 3. Batch synthesis with SettingPreset speaker + Section 8 content verification
    novel = "「おはよう、楓だよ」\n「……あっ、はぁ……だめ」\n"
    spec = spm.to_speaker_spec(sp, pm)
    job = extract_novel_to_job(
        novel,
        project_name="orig_char_batch",
        mode="r18_strict",
        speakers={spec.name: spec},
        default_speaker=spec.name,
        auto_assign_default_speaker=True,
    )
    apply_moaning_rules(job, cond1_span_ids=[2], moaning_lexicon=[], dry_run=False)

    run1 = run_script_batch(
        job=job,
        export_format="wav",
        engine=engine,
        preset_manager=pm,
        layout=layout,
        setting_preset_manager=spm,
    )
    assert run1.generated_count == 2
    assert run1.records[0].effective_caption == "楓の通常キャプション"
    assert run1.records[1].effective_caption == "楓の喘ぎキャプション"
    assert run1.records[0].seed == 777
    dur_at_125 = run1.records[0].duration_sec

    ver = verify_batch_contents(
        job=job,
        records=run1.records,
        engine=engine,
        preset_manager=pm,
        setting_preset_manager=spm,
    )
    assert ver.passed is True

    # Changing speaker's duration_scale busts cache and produces different audio duration
    job.speakers[spec.name].duration_scale = 0.80
    run2 = run_script_batch(
        job=job,
        export_format="wav",
        engine=engine,
        preset_manager=pm,
        layout=layout,
        setting_preset_manager=spm,
    )
    assert run2.generated_count == 2
    assert run2.reused_count == 0
    assert run2.records[0].duration_sec < dur_at_125

    # Re-assigning speaker to vp_a works even if speaker name didn't change
    job.speakers[spec.name].preset_id = vp_a.preset_id
    run3 = run_script_batch(
        job=job,
        export_format="wav",
        engine=engine,
        preset_manager=pm,
        layout=layout,
        setting_preset_manager=spm,
    )
    assert run3.generated_count == 2
    ver3 = verify_batch_contents(
        job=job,
        records=run3.records,
        engine=engine,
        preset_manager=pm,
        setting_preset_manager=spm,
    )
    assert ver3.passed is True


def test_cli_extract_auto_discovers_setting_presets(tmp_path: Path) -> None:
    layout = ensure_layout(tmp_path / "IrodoriTTS")
    wav_a = _make_sample_wav(tmp_path / "a.wav")
    pm = PresetManager(layout.presets)
    vp = pm.create_custom_preset(speaker_name="声A", game_title="Base", audio_files=[wav_a])
    spm = SettingPresetManager(layout.setting_presets)
    sp, _ = spm.upsert_preset(
        display_name="オリキャラ_凛",
        voice_preset_id=vp.preset_id,
        normal_caption="凛の通常",
        moaning_caption="凛の喘ぎ",
        duration_scale=1.15,
        cfg_scale_speaker=6.0,
        voice_preset_manager=pm,
    )

    novel_file = tmp_path / "novel.txt"
    novel_file.write_text("「テスト台詞」\n", encoding="utf-8")
    out_job = tmp_path / "job.json"
    rc = cli_main(
        [
            "extract",
            "--novel",
            str(novel_file),
            "--presets-dir",
            str(layout.presets),
            "--default-speaker",
            sp.display_name,
            "--auto-default-speaker",
            "--out",
            str(out_job),
        ]
    )
    assert rc == 0
    loaded = ScriptJob.load_json(out_job)
    assert "オリキャラ_凛" in loaded.speakers
    assert loaded.speakers["オリキャラ_凛"].setting_preset_id == sp.setting_id
    assert loaded.speakers["オリキャラ_凛"].duration_scale == 1.15
    assert loaded.speakers["オリキャラ_凛"].cfg_scale_speaker == 6.0


def test_v4_to_v5_setting_preset_import_non_destructive(tmp_path: Path) -> None:
    """v4 setting presets in Drive/setting_presets/ can be safely copied & converted to v5 without mutating v4."""
    layout = ensure_layout(tmp_path / "IrodoriTTS")
    v4_file = layout.legacy_v4_setting_presets / "legacy_sakura.json"
    v4_payload = {
        "setting_id": "legacy_sakura",
        "display_name": "桜（v4版）",
        "voice_preset_id": "amakano_hijiri",
        "style_name": "おほ声（高音キャラ補正）",
        "apply_note_transforms": True,
        "normal_caption": "落ち着いた声",
        "moaning_caption": "喘ぎ声",
        "caption_override": "",
        "seed": 123,
        "truncation_factor": 0.95,
        "duration_scale": 1.1,
        "num_steps": 0,
        "cfg_scale_text": 3.0,
        "cfg_scale_caption": 9.5,
        "cfg_scale_speaker": 3.5,
        "notes": "お気に入り",
    }
    raw_before = json.dumps(v4_payload, ensure_ascii=False, indent=2)
    v4_file.write_text(raw_before, encoding="utf-8")

    spm_v5 = SettingPresetManager(layout.setting_presets)
    assert len(spm_v5.list_presets()) == 0

    imported, skipped = spm_v5.import_all_from_legacy(layout.legacy_v4_setting_presets)
    assert len(imported) == 1
    assert skipped == []
    migrated = imported[0]
    assert migrated.display_name == "桜（v4版）"
    assert migrated.voice_preset_id == "amakano_hijiri"
    assert migrated.style_name == "おほ声（v5強吐息）"
    assert migrated.cfg_scale_style == 9.5
    assert migrated.cfg_scale_tag == 5.0
    assert migrated.engine_generation == "v5"
    assert "[v4インポート]" in migrated.notes

    # Original v4 file untouched
    assert v4_file.read_text(encoding="utf-8") == raw_before

    # Second batch import skips already-imported preset
    imported2, skipped2 = spm_v5.import_all_from_legacy(layout.legacy_v4_setting_presets)
    assert imported2 == []
    assert skipped2 == ["桜（v4版）"]


def test_gradio_ui_setting_preset_save_restore_edit_and_batch_flow() -> None:
    """End-to-end Gradio Client test: Tab 1 save & restore -> Tab 3 edit -> Tab 2 apply & verify."""
    drive_base = REPO_ROOT / ".pytest_cache" / "setting_preset_ui_e2e"
    if drive_base.exists():
        shutil.rmtree(drive_base, ignore_errors=True)
    orig_cwd = os.getcwd()
    fake_cwd = tempfile.mkdtemp(prefix="fake_colab_sp_cwd_")
    try:
        layout = ensure_layout(drive_base, template_dir=REPO_ROOT / "config_templates")
        sample_wav = _make_sample_wav(drive_base / "_seed.wav", 440.0)
        sample_wav2 = _make_sample_wav(drive_base / "_seed2.wav", 580.0)

        pm = PresetManager(layout.presets)
        p1 = pm.create_custom_preset(speaker_name="ベースA", game_title="Base", audio_files=[sample_wav])
        p2 = pm.create_custom_preset(speaker_name="ベースB", game_title="Base", audio_files=[sample_wav2])
        spm = SettingPresetManager(layout.setting_presets)
        eng = MockTTSEngine(profile_choice="auto")

        os.chdir(fake_cwd)
        app = build_studio_app(
            layout=layout,
            engine=eng,
            preset_manager=pm,
            setting_preset_manager=spm,
        )
        _, url, _ = app.launch(
            prevent_thread_lock=True,
            quiet=True,
            allowed_paths=build_allowed_paths(layout, raw_drive_root=drive_base),
            show_error=True,
        )
        try:
            client = Client(url, verbose=False)

            # 1. Save a SettingPreset from Tab 1 with custom speed, seed, v5 CFGs, and caption override
            save_res = client.predict(
                "オリキャラ_桜",
                "少しゆっくりお姉さん",
                p2.preset_id,
                "通常",
                False,
                999,
                0.75,
                1.20,
                16,
                4.0,
                6.5,
                7.5,
                7.0,
                3.5,
                "落ち着いた低めの若い女性の声。ゆっくり優しく話す。",
                "大人の女性の声質。",
                "",
                api_name="/_on_os_save_setting_preset",
            )
            assert "新規保存" in save_res[1]
            saved_presets = spm.list_presets()
            assert len(saved_presets) == 1
            saved_id = saved_presets[0].setting_id

            # 2. Restore that SettingPreset in Tab 1 and verify EVERY parameter round-trips
            restored = client.predict(saved_id, api_name="/_on_os_setting_preset_change")
            assert restored[0] == p2.preset_id  # voice preset
            assert restored[1] and Path(restored[1]).is_file()  # preview clip
            assert restored[2] == "通常"  # style
            assert restored[3] is False  # apply_note_transforms
            assert int(restored[4]) == 999  # seed
            assert abs(float(restored[5]) - 0.75) < 1e-6  # truncation_factor
            assert abs(float(restored[6]) - 1.20) < 1e-6  # duration_scale
            assert int(restored[7]) == 16  # num_steps
            assert abs(float(restored[8]) - 4.0) < 1e-6  # cfg_scale_text
            assert abs(float(restored[9]) - 6.5) < 1e-6  # cfg_scale_style
            assert abs(float(restored[10]) - 7.5) < 1e-6  # cfg_scale_tag
            assert abs(float(restored[11]) - 7.0) < 1e-6  # cfg_scale_speaker
            assert abs(float(restored[12]) - 3.5) < 1e-6  # cfg_scale_voice
            assert restored[13] == "落ち着いた低めの若い女性の声。ゆっくり優しく話す。"
            assert restored[14] == "大人の女性の声質。"
            assert restored[15] == "オリキャラ_桜"
            assert restored[16] == "少しゆっくりお姉さん"

            # 3. Edit advanced parameters in Tab 3 Setting Preset manager
            edit_res = client.predict(
                saved_id,
                "オリキャラ_桜",
                p2.preset_id,
                "編集後のVoice Caption",
                "編集後の通常キャプション",
                "編集後の喘ぎキャプション",
                "",
                "Tab3で調整済み",
                "通常",
                True,
                888,
                0.80,
                1.10,
                12,
                3.5,
                5.5,
                6.0,
                6.5,
                3.0,
                api_name="/_on_sp_save",
            )
            assert "上書き保存" in edit_res[1]
            reloaded_sp = spm.get_preset(saved_id)
            assert reloaded_sp.seed == 888
            assert reloaded_sp.duration_scale == 1.10
            assert reloaded_sp.voice_caption == "編集後のVoice Caption"
            assert reloaded_sp.moaning_caption == "編集後の喘ぎキャプション"
            assert reloaded_sp.cfg_scale_style == 5.5
            assert reloaded_sp.cfg_scale_tag == 6.0

            # 4. Tab 2: Extract novel with SettingPreset as default speaker
            extract_res = client.predict(
                "「こんにちは、桜だよ」\n「……あっ、やめて」\n",
                "sakura_novel",
                "r18_strict",
                f"{SETTING_REF_PREFIX}{saved_id}",
                f"{VOICE_REF_PREFIX}{p1.preset_id}",
                api_name="/_on_extract_novel",
            )
            assert "合格" in extract_res[1]
            assert "オリキャラ_桜" in extract_res[3]
            assert "x1.10" in extract_res[3]

            # 5. Tab 2: Re-apply a different base VoicePreset to the speaker via speaker mapping panel
            map_res = client.predict(
                "オリキャラ_桜",
                f"{VOICE_REF_PREFIX}{p1.preset_id}",
                api_name="/_on_apply_speaker_preset",
            )
            assert "適用しました" in map_res[1]
            assert p1.display_name in map_res[2]
        finally:
            app.close()
    finally:
        os.chdir(orig_cwd)
        shutil.rmtree(fake_cwd, ignore_errors=True)
        shutil.rmtree(drive_base, ignore_errors=True)
