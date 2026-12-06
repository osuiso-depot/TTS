"""Tests for GPU auto-detection matrix, Gradio UI smoke build, and Colab notebook syntax."""

from __future__ import annotations

import json
from pathlib import Path

from irodori_studio.drive_storage import ensure_layout
from irodori_studio.gpu_profile import GPUInfo, resolve_profile_choice, select_recommended_profile
from irodori_studio.preset_manager import PresetManager
from irodori_studio.tts_engine import MockTTSEngine
from irodori_studio.ui.gradio_app import build_studio_app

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
        assert prof.hf_checkpoint == "Aratako/Irodori-TTS-v4-Large"
        assert prof.model_precision == "bf16"
        assert prof.warnings == ()

    t4_prof = select_recommended_profile(t4)
    assert t4_prof.preset_key == "balanced"
    assert t4_prof.hf_checkpoint == "Aratako/Irodori-TTS-v4.1-Small"
    assert t4_prof.model_precision == "fp32"

    # Explicit fast MeanFlow override on T4
    t4_fast = resolve_profile_choice("fast", t4)
    assert t4_fast.hf_checkpoint == "Aratako/Irodori-TTS-v4.1-Small-MF"
    assert t4_fast.is_meanflow is True
    assert t4_fast.default_steps == 4
    assert t4_fast.model_precision == "fp32"

    # Explicit large_int8 override
    t4_int8 = resolve_profile_choice("large_int8", t4)
    assert t4_int8.hf_checkpoint == "Aratako/Irodori-TTS-v4-Large-Quantized/int8-weight-only"

    # CPU warning
    cpu_prof = select_recommended_profile(cpu)
    assert cpu_prof.model_device == "cpu"
    assert len(cpu_prof.warnings) >= 1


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

