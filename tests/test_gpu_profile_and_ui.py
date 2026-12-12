"""Tests for GPU auto-detection matrix, Gradio UI smoke build, and Colab notebook syntax."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from gradio_client import Client

from irodori_studio.audio_io import DEFAULT_SAMPLE_RATE, write_wav_float32
from irodori_studio.drive_storage import DriveLayout, ensure_layout
from irodori_studio.gpu_profile import GPUInfo, resolve_profile_choice, select_recommended_profile
from irodori_studio.preset_manager import PresetManager
from irodori_studio.tts_engine import MockTTSEngine, SynthesizeParams
from irodori_studio.ui.gradio_app import build_allowed_paths, build_studio_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_gpu_auto_selection_matrix() -> None:
    l4 = GPUInfo(available=True, name="NVIDIA L4", vram_gb=22.5, compute_major=8, compute_minor=9)
    a100 = GPUInfo(available=True, name="NVIDIA A100-SXM4-40GB", vram_gb=40.0, compute_major=8, compute_minor=0)
    h100 = GPUInfo(available=True, name="NVIDIA H100 80GB", vram_gb=80.0, compute_major=9, compute_minor=0)
    t4 = GPUInfo(available=True, name="Tesla T4", vram_gb=15.0, compute_major=7, compute_minor=5)
    cpu = GPUInfo(available=False, name="CPU", vram_gb=0.0, compute_major=0, compute_minor=0)

    for high_gpu in (l4, a100, h100):
        prof = select_recommended_profile(high_gpu)
        assert prof.preset_key == "quality"
        assert prof.hf_checkpoint == "Aratako/Irodori-TTS-v5-Small"
        assert prof.model_precision == "bf16"
        assert prof.default_steps == 40
        assert prof.warnings == ()

    t4_prof = select_recommended_profile(t4)
    assert t4_prof.preset_key == "quality"
    assert t4_prof.hf_checkpoint == "Aratako/Irodori-TTS-v5-Small"
    assert t4_prof.model_precision == "fp32"

    # Explicit fast MeanFlow override on T4
    t4_fast = resolve_profile_choice("fast", t4)
    assert t4_fast.hf_checkpoint == "Aratako/Irodori-TTS-v5-Small-MF"
    assert t4_fast.is_meanflow is True
    assert t4_fast.default_steps == 4
    assert t4_fast.model_precision == "fp32"

    # Explicit quantized_int8 and legacy alias large_int8 / balanced
    t4_int8 = resolve_profile_choice("quantized_int8", t4)
    assert t4_int8.hf_checkpoint == "Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only"
    assert resolve_profile_choice("large_int8", t4).hf_checkpoint == t4_int8.hf_checkpoint
    assert resolve_profile_choice("balanced", t4).hf_checkpoint == "Aratako/Irodori-TTS-v5-Small"

    # FP8 on T4 emits warning
    t4_fp8 = resolve_profile_choice("quantized_fp8", t4)
    assert t4_fp8.hf_checkpoint == "Aratako/Irodori-TTS-v5-Small-Quantized/float8-weight-only"
    assert len(t4_fp8.warnings) >= 1

    # CPU warning
    cpu_prof = select_recommended_profile(cpu)
    assert cpu_prof.model_device == "cpu"
    assert len(cpu_prof.warnings) >= 1


def test_drive_layout_generation_isolation_and_shared_presets(tmp_path: Path) -> None:
    """v4 and v5 share presets/config/projects/outputs while isolating setting_presets & tar snapshots."""
    root = tmp_path / "IrodoriTTS"
    v4_layout = DriveLayout.from_root(root, engine_gen="v4")
    v5_layout = DriveLayout.from_root(root, engine_gen="v5")

    assert v4_layout.presets == v5_layout.presets
    assert v4_layout.config == v5_layout.config
    assert v4_layout.projects == v5_layout.projects
    assert v4_layout.outputs == v5_layout.outputs

    assert v4_layout.setting_presets != v5_layout.setting_presets
    assert v5_layout.legacy_v4_setting_presets == v4_layout.setting_presets
    assert v4_layout.hf_snapshot_path.name == "hf_models_cache.tar"
    assert v5_layout.hf_snapshot_path.name == "hf_models_v5.tar"
    assert v4_layout.env_snapshot_path("abc123").name == "irodori_env_cu128_abc123.tar"
    assert v5_layout.env_snapshot_path("abc123").name == "irodori_env_v5_cu128_abc123.tar"

    # Voice caption mutual exclusion with reference audio in SynthesizeParams
    p = SynthesizeParams(text="テスト", voice_caption="女性の声", style_caption="明るく")
    assert p.resolved_voice_caption(has_ref=True) is None
    assert p.resolved_voice_caption(has_ref=False) == "女性の声"
    assert p.resolved_voice_caption(has_ref=False, is_meanflow=True) is None
    assert p.resolved_style_caption() == "明るく"


def test_gradio_ui_builds_cleanly(tmp_path: Path) -> None:
    layout = ensure_layout(
        tmp_path / "IrodoriTTS",
        template_dir=REPO_ROOT / "config_templates",
    )
    # Also verify nested preset folder (e.g. accidental presets/presets/<id>/preset.json) is discovered
    nested = layout.presets / "presets" / "nested_char"
    nested.mkdir(parents=True)
    (nested / "preset.json").write_text(
        json.dumps(
            {
                "preset_id": "nested_char",
                "display_name": "[Nested] テスト",
                "game_title": "Nested",
                "speaker_name": "テスト",
                "clips": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    pm = PresetManager(layout.presets)
    assert len(pm.list_presets()) == 1
    assert pm.preset_dir("nested_char") == nested
    engine = MockTTSEngine(profile_choice="auto")
    app = build_studio_app(layout=layout, engine=engine, preset_manager=pm)
    assert app is not None


def test_gradio_external_drive_preset_switch_and_oneshot() -> None:
    """Regression test: preset switching & oneshot synthesis must succeed when drive_root != cwd and outside TEMP."""
    # Place drive_root inside repo workspace (outside TEMP) while chdir into a temp cwd
    drive_base = REPO_ROOT / ".pytest_cache" / "ext_drive_regression"
    if drive_base.exists():
        shutil.rmtree(drive_base, ignore_errors=True)
    orig_cwd = os.getcwd()
    fake_cwd = tempfile.mkdtemp(prefix="fake_colab_cwd_")
    try:
        layout = ensure_layout(drive_base, template_dir=REPO_ROOT / "config_templates")
        sample_wav = drive_base / "_seed.wav"
        t = np.linspace(0, 0.5, DEFAULT_SAMPLE_RATE // 2, endpoint=False, dtype=np.float32)
        write_wav_float32(sample_wav, 0.15 * np.sin(2 * np.pi * 440.0 * t), DEFAULT_SAMPLE_RATE)

        pm = PresetManager(layout.presets)
        p1 = pm.create_custom_preset(speaker_name="キャラA", game_title="Game1", audio_files=[sample_wav])
        p2 = pm.create_custom_preset(speaker_name="キャラB", game_title="Game1", audio_files=[sample_wav])
        eng = MockTTSEngine(profile_choice="auto")

        os.chdir(fake_cwd)
        app = build_studio_app(layout=layout, engine=eng, preset_manager=pm)
        _, url, _ = app.launch(
            prevent_thread_lock=True,
            quiet=True,
            allowed_paths=build_allowed_paths(layout, raw_drive_root=drive_base),
            show_error=True,
        )
        try:
            client = Client(url, verbose=False)
            switched = client.predict(p2.preset_id, api_name="/_on_os_preset_change")
            assert switched and Path(switched).is_file()

            out_audio, out_dl, out_info = client.predict(
                "テストのセリフだよ",
                p1.preset_id,
                "通常",
                "wav",
                True,
                42,
                0.85,
                1.0,
                0,
                3.0,
                5.0,
                5.0,
                5.0,
                3.0,
                "",
                "",
                "",
                api_name="/_on_os_generate",
            )
            assert out_audio and Path(out_audio).is_file()
            assert out_dl and Path(out_dl).is_file()
            assert "生成完了" in out_info
        finally:
            app.close()
    finally:
        os.chdir(orig_cwd)
        shutil.rmtree(fake_cwd, ignore_errors=True)
        shutil.rmtree(drive_base, ignore_errors=True)


def test_colab_notebook_json_and_python_syntax() -> None:
    nb_path = REPO_ROOT / "colab" / "Irodori_TTS_Colab_Studio.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 1
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        compile(src, f"{nb_path.name}#cell{idx}", "exec")


def test_colab_notebook_v5_branch_isolated_snapshots_and_gpu_guard() -> None:
    """Regression test: v5 notebook uses main upstream, v5 studio branch, isolated tar snapshots, and GPU guard."""
    nb_path = REPO_ROOT / "colab" / "Irodori_TTS_Colab_Studio.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    main_src = "".join(code_cells[0]["source"])

    normalized_src = " ".join(main_src.split())
    assert 'ENGINE_GEN = "v5"' in normalized_src
    assert 'IRODORI_TTS_REF = "main"' in normalized_src
    assert 'STUDIO_REPO_BRANCH = "v5"' in normalized_src
    assert 'f"irodori_env_{ENGINE_GEN}_cu128_{lock_hash}.tar"' in normalized_src
    assert 'f"hf_models_{ENGINE_GEN}.tar"' in normalized_src
    assert "from irodori_tts.audio_io import load_audio" in main_src

    # Must allow early abort when Colab assigns an unexpected GPU (e.g. T4 instead of A100)
    assert "EXPECTED_GPU" in main_src
    assert "EXPECTED_GPU.upper()" in main_src

    # Must preserve trailing output on command failure so IDE truncation never hides the root cause
    assert "deque(" in main_src
    assert "USE_AUTH" in main_src
    assert "display(Markdown(" in main_src

    # Committed notebook should keep cell outputs clean
    assert code_cells[0].get("outputs", []) == []


