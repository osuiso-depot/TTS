"""Tests for empirically verified Hybrid E-pattern oho-goe styles, deep-merge config, and UI controls."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import yaml
from gradio_client import Client

from irodori_studio.audio_io import DEFAULT_SAMPLE_RATE, write_wav_float32
from irodori_studio.batch_runner import run_oneshot
from irodori_studio.drive_storage import ensure_layout, load_user_dictionaries
from irodori_studio.preset_manager import PresetManager
from irodori_studio.script_spec.transforms import apply_oho_hybrid_pattern
from irodori_studio.setting_preset_manager import SettingPresetManager
from irodori_studio.tts_engine import MockTTSEngine
from irodori_studio.ui.gradio_app import build_allowed_paths, build_studio_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sample_wav(path: Path) -> Path:
    t = np.linspace(0, 0.5, DEFAULT_SAMPLE_RATE // 2, endpoint=False, dtype=np.float32)
    return write_wav_float32(path, 0.2 * np.sin(2 * np.pi * 440.0 * t), DEFAULT_SAMPLE_RATE)


def test_apply_oho_hybrid_pattern_routing_and_non_destructive() -> None:
    # 1. Pure oho burst
    assert apply_oho_hybrid_pattern("お゛っほぉ～んっ♥") == "💥🥵お゛っほぉ～んっ♥💥🥵"

    # 2. Comma-staggered oho burst preserved as single 💥🥵-framed beat
    assert (
        apply_oho_hybrid_pattern("おォ、おほぉ、お゛お゛ンっっ♥♥")
        == "💥🥵おォ、おほぉ、お゛お゛ンっっ♥♥💥🥵"
    )

    # 3. Mixed oho + articulated dialogue keeps \u3000 beat pauses and routes 💋💋 / 😭🥺 to dialogue
    mixed = "お゛っほぉ～んっ♥　お゛っほっ、子宮に、効くぅ～～んっ♥　おォ、おほぉ、お゛お゛ンっっ♥♥"
    out = apply_oho_hybrid_pattern(mixed)
    assert out == (
        "💥🥵お゛っほぉ～んっ♥💥🥵　"
        "💥🥵お゛っほっ、💋💋子宮に、😭🥺効くぅ～～んっ♥💥🥵　"
        "💥🥵おォ、おほぉ、お゛お゛ンっっ♥♥💥🥵"
    )

    # 4. Already manually tagged E-pattern string is preserved 100% verbatim
    manual_e = (
        "💥🥵お゛っほぉ～んっ♥　"
        "💥🥵チンポ、💋💋子宮に💋💋どちゅ😭どちゅっ😭🥺効くぅ～～んっ♥💥🥵　"
        "💥🥵お゛っほっ♥💥🥵　"
        "💥🥵お゛💥🥵お゛💥🥵おォ、おほぉ、お゛お゛ンっっ♥♥💥🥵"
    )
    assert apply_oho_hybrid_pattern(manual_e) == manual_e


def test_load_user_dictionaries_deep_merges_v5_style_presets(tmp_path: Path) -> None:
    """Existing Drive style_presets_v5.yaml without new styles still receives built-in v5 styles."""
    layout = ensure_layout(tmp_path / "IrodoriTTS")
    custom_yaml = {
        "default_normal_caption": "カスタム既定キャプション",
        "oneshot_style_presets": {
            "通常": {
                "mode": "normal",
                "pattern_mode": "v5_tag",
                "prefix_tag": "[calm]",
                "caption_override": "ユーザー編集済み通常",
            },
            "ユーザー独自スタイル": {
                "mode": "normal",
                "pattern_mode": "v5_tag",
                "prefix_tag": "[gentle]",
                "caption_override": "",
            },
        },
    }
    (layout.config / "style_presets_v5.yaml").write_text(
        yaml.safe_dump(custom_yaml, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    dicts = load_user_dictionaries(layout.config)
    styles = dicts.caption_presets["oneshot_style_presets"]
    # User customizations preserved
    assert styles["通常"]["caption_override"] == "ユーザー編集済み通常"
    assert "ユーザー独自スタイル" in styles
    # Built-in v5 styles automatically merged in
    assert "喘ぎ（v5タグ）" in styles
    assert "おほ声（v5強吐息）" in styles
    assert styles["おほ声（v5強吐息）"]["recommended_params"]["cfg_scale_style"] == 7.0
    assert styles["おほ声（v5強吐息）"]["recommended_params"]["cfg_scale_tag"] == 7.0


def test_run_oneshot_oho_preserves_expressive_marks_and_replaces_censored(tmp_path: Path) -> None:
    layout = ensure_layout(tmp_path / "IrodoriTTS", template_dir=REPO_ROOT / "config_templates")
    wav = _make_sample_wav(tmp_path / "ref.wav")
    pm = PresetManager(layout.presets)
    vp = pm.create_custom_preset(speaker_name="聖", game_title="Amakano", audio_files=[wav])
    eng = MockTTSEngine(profile_choice="auto")
    dicts = load_user_dictionaries(layout.config)
    dicts.replacement_table["チ〇ポ"] = "チンポ"

    res = run_oneshot(
        text="お゛っほぉ～んっ♥　チ〇ポ、子宮に、効くぅ～～んっ♥",
        preset_id=vp.preset_id,
        style_name="おほ声（v5強吐息）",
        export_format="wav",
        engine=eng,
        preset_manager=pm,
        layout=layout,
        dicts=dicts,
        apply_note_transforms=True,
        truncation_factor=0.95,
        cfg_scale_style=7.0,
        cfg_scale_tag=7.0,
        cfg_scale_speaker=4.5,
    )
    # Censored word replaced, while ♥, \u3000, お゛ are preserved and v5 tags applied!
    assert "チンポ" in res.synthesis_text
    assert "〇" not in res.synthesis_text
    assert "♥" in res.synthesis_text
    assert "\u3000" in res.synthesis_text
    assert "お゛っほぉ～んっ♥" in res.synthesis_text
    assert "[heavy breathing, trembling, ecstatic moan]" in res.synthesis_text
    assert "[shaky exhale]" in res.synthesis_text
    assert "喉を鳴らす太めの吐息" in res.effective_style_caption
    assert res.effective_voice_caption == ""  # excluded because reference audio is present


def test_gradio_ui_oho_recommended_params_and_high_cfg_caption_roundtrip() -> None:
    """Gradio UI supports CFG Caption up to 12.0, Truncation 0.98, and style recommended-params apply."""
    drive_base = REPO_ROOT / ".pytest_cache" / "oho_ui_e2e"
    if drive_base.exists():
        shutil.rmtree(drive_base, ignore_errors=True)
    orig_cwd = os.getcwd()
    fake_cwd = tempfile.mkdtemp(prefix="fake_colab_oho_cwd_")
    try:
        layout = ensure_layout(drive_base, template_dir=REPO_ROOT / "config_templates")
        sample_wav = _make_sample_wav(drive_base / "_seed.wav")
        pm = PresetManager(layout.presets)
        p1 = pm.create_custom_preset(speaker_name="桐花", game_title="Base", audio_files=[sample_wav])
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

            # 1. Apply recommended params for v5 oho style
            rec_res = client.predict("おほ声（v5強吐息）", api_name="/_on_os_apply_style_params")
            assert rec_res[0] is True  # apply_note
            assert abs(float(rec_res[1]) - 0.95) < 1e-6  # truncation_factor
            assert abs(float(rec_res[2]) - 1.05) < 1e-6  # duration_scale
            assert abs(float(rec_res[3]) - 3.0) < 1e-6  # cfg_text
            assert abs(float(rec_res[4]) - 7.0) < 1e-6  # cfg_style
            assert abs(float(rec_res[5]) - 7.0) < 1e-6  # cfg_tag
            assert abs(float(rec_res[6]) - 4.5) < 1e-6  # cfg_speaker
            assert abs(float(rec_res[7]) - 3.0) < 1e-6  # cfg_voice
            assert "おほ声（v5強吐息）" in rec_res[8]

            # 2. Save & restore a v5 SettingPreset with CFG Style = 10.5, CFG Tag = 8.0, Truncation = 0.98
            save_res = client.predict(
                "桐花_おほ声チューン",
                "v5強吐息テスト",
                p1.preset_id,
                "おほ声（v5強吐息）",
                True,
                42,
                0.98,
                1.05,
                0,
                3.0,
                10.5,
                8.0,
                4.5,
                3.0,
                "",
                "",
                "",
                api_name="/_on_os_save_setting_preset",
            )
            assert "新規保存" in save_res[1]
            saved_id = spm.list_presets()[0].setting_id

            restored = client.predict(saved_id, api_name="/_on_os_setting_preset_change")
            assert restored[2] == "おほ声（v5強吐息）"
            assert abs(float(restored[5]) - 0.98) < 1e-6
            assert abs(float(restored[9]) - 10.5) < 1e-6  # cfg_style
            assert abs(float(restored[10]) - 8.0) < 1e-6  # cfg_tag
            assert abs(float(restored[11]) - 4.5) < 1e-6  # cfg_speaker

            # 3. Run one-shot generation with the v5 oho style
            out_audio, out_dl, out_info = client.predict(
                "お゛っほぉ～んっ♥　効くぅ～～んっ♥",
                p1.preset_id,
                "おほ声（v5強吐息）",
                "wav",
                True,
                42,
                0.98,
                1.05,
                0,
                3.0,
                10.5,
                8.0,
                4.5,
                3.0,
                "",
                "",
                saved_id,
                api_name="/_on_os_generate",
            )
            assert out_audio and Path(out_audio).is_file()
            assert out_dl and Path(out_dl).is_file()
            assert "生成完了" in out_info
            assert "喉を鳴らす太めの吐息" in out_info
        finally:
            app.close()
    finally:
        os.chdir(orig_cwd)
        shutil.rmtree(fake_cwd, ignore_errors=True)
        shutil.rmtree(drive_base, ignore_errors=True)

