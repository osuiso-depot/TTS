"""Google Drive (5TB) persistent workspace, caching, and user dictionary management."""

from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_DRIVE_ROOT = Path("/content/drive/MyDrive/IrodoriTTS")
ENGINE_GENERATION = "v5"


@dataclass(frozen=True)
class DriveLayout:
    """Canonical directory layout inside Google Drive (or local staging directory).

    Shared assets (voice presets + DACVAE latents, R18 dictionaries, projects, outputs)
    live at the root so they can be reused across Irodori-TTS generations without copying.
    Generation-specific assets (v5+ setting presets, snapshots) live under ``engines/<gen>/``
    or carry a generation suffix so v4 and v5+ coexist cleanly.
    """

    root: Path
    hf_cache: Path
    env_cache: Path
    presets: Path
    setting_presets: Path
    legacy_v4_setting_presets: Path
    engines_root: Path
    engine_dir: Path
    config: Path
    projects: Path
    outputs: Path
    oneshot_outputs: Path
    batch_outputs: Path
    engine_gen: str = ENGINE_GENERATION

    @classmethod
    def from_root(cls, root: str | Path, *, engine_gen: str = ENGINE_GENERATION) -> DriveLayout:
        base = Path(root).expanduser().resolve()
        gen = (engine_gen or ENGINE_GENERATION).strip()
        outputs = base / "outputs"
        engines_root = base / "engines"
        engine_dir = engines_root / gen
        legacy_v4_sp = base / "setting_presets"
        sp_dir = legacy_v4_sp if gen == "v4" else (engine_dir / "setting_presets")
        return cls(
            root=base,
            hf_cache=base / "hf_cache",
            env_cache=base / "env_cache",
            presets=base / "presets",
            setting_presets=sp_dir,
            legacy_v4_setting_presets=legacy_v4_sp,
            engines_root=engines_root,
            engine_dir=engine_dir,
            config=base / "config",
            projects=base / "projects",
            outputs=outputs,
            oneshot_outputs=outputs / "oneshot",
            batch_outputs=outputs / "batches",
            engine_gen=gen,
        )

    @property
    def hf_snapshot_path(self) -> Path:
        if self.engine_gen == "v4":
            return self.hf_cache / "hf_models_cache.tar"
        return self.hf_cache / f"hf_models_{self.engine_gen}.tar"

    def env_snapshot_path(self, lock_hash: str, extra: str = "cu128") -> Path:
        if self.engine_gen == "v4":
            return self.env_cache / f"irodori_env_{extra}_{lock_hash}.tar"
        return self.env_cache / f"irodori_env_{self.engine_gen}_{extra}_{lock_hash}.tar"


def ensure_layout(
    root: str | Path,
    *,
    template_dir: str | Path | None = None,
    engine_gen: str = ENGINE_GENERATION,
) -> DriveLayout:
    """Create persistent directory tree and seed missing config files from safe templates."""
    layout = DriveLayout.from_root(root, engine_gen=engine_gen)
    for folder in (
        layout.root,
        layout.hf_cache,
        layout.env_cache,
        layout.presets,
        layout.legacy_v4_setting_presets,
        layout.engines_root,
        layout.engine_dir,
        layout.setting_presets,
        layout.config,
        layout.projects,
        layout.outputs,
        layout.oneshot_outputs,
        layout.batch_outputs,
    ):
        folder.mkdir(parents=True, exist_ok=True)

    if template_dir is not None:
        tdir = Path(template_dir)
        if tdir.is_dir():
            mapping = {
                "replacement_table.sample.yaml": "replacement_table.yaml",
                "moaning_lexicon.sample.yaml": "moaning_lexicon.yaml",
                "ignore_symbols.yaml": "ignore_symbols.yaml",
                "caption_presets.yaml": "caption_presets.yaml",
                "style_presets_v5.yaml": "style_presets_v5.yaml",
            }
            for src_name, dst_name in mapping.items():
                src = tdir / src_name
                dst = layout.config / dst_name
                if src.is_file() and not dst.exists():
                    shutil.copy2(src, dst)

    return layout


def configure_environment_caches(layout: DriveLayout) -> dict[str, str]:
    """Configure Hugging Face, PyTorch, and uv caches safely.

    Google Drive on Colab is a FUSE mount that does not fully support POSIX symlinks or file locks
    required by `uv` and `huggingface_hub`. When running under `/content/drive`, keep live cache
    directories on Colab's local ext4 SSD (`/content/.cache` / `/tmp`) while Drive stores tar
    snapshots, presets, configs, and outputs.
    """
    is_colab_drive = str(layout.root).replace("\\", "/").startswith("/content/drive")
    if is_colab_drive:
        defaults = {
            "HF_HOME": "/content/.cache/huggingface",
            "HUGGINGFACE_HUB_CACHE": "/content/.cache/huggingface/hub",
            "TORCH_HOME": "/content/.cache/torch",
            "UV_CACHE_DIR": "/tmp/uv_cache",
            "PIP_CACHE_DIR": "/tmp/pip_cache",
        }
    else:
        defaults = {
            "HF_HOME": str(layout.hf_cache),
            "HUGGINGFACE_HUB_CACHE": str(layout.hf_cache / "hub"),
            "TORCH_HOME": str(layout.hf_cache / "torch"),
            "UV_CACHE_DIR": str(layout.env_cache / "uv_cache"),
            "PIP_CACHE_DIR": str(layout.env_cache / "pip_cache"),
        }

    resolved: dict[str, str] = {}
    for key, fallback in defaults.items():
        val = os.environ.get(key) or fallback
        Path(val).mkdir(parents=True, exist_ok=True)
        os.environ[key] = val
        resolved[key] = val
    return resolved


@dataclass
class UserDictionaries:
    """External input data for the note.com R18 specification (Section 0)."""

    replacement_table: dict[str, str]
    moaning_lexicon: list[str]
    ignore_symbols: list[str]
    caption_presets: dict[str, Any]

    @classmethod
    def default(cls) -> UserDictionaries:
        return cls(
            replacement_table={},
            moaning_lexicon=[],
            ignore_symbols=["♡", "♥", "❤", "💕", "★", "☆", "♪", "♫"],
            caption_presets={
                "default_voice_caption": "若い女性の声。澄んでいて自然で、近い距離感の声質。",
                "default_normal_caption": "落ち着いた自然な話し方。一定のペースで明瞭に、近い距離感で話す。",
                "moaning_caption_templates": {
                    "common": "息を乱し、熱っぽく潤んだ響きで、快感に声を震わせながら喘ぐように話す。",
                    "husky": "掠れた息づかいが混じり、震える声で、抑えきれない喘ぎを漏らすように話す。",
                    "oho_mature": "喉を鳴らす太めの吐息と熱っぽいうめきを混ぜ、呂律が回らないように力なく喘ぐように話す。",
                },
                "oneshot_style_presets": {
                    "通常": {
                        "mode": "normal",
                        "pattern_mode": "v5_tag",
                        "prefix_tag": "[calm, natural]",
                        "suffix_tag": "",
                        "wrap_scope_tag": "",
                        "caption_override": "",
                        "recommended_params": {
                            "apply_note_transforms": True,
                            "truncation_factor": 0.85,
                            "duration_scale": 1.0,
                            "cfg_scale_text": 3.0,
                            "cfg_scale_voice": 3.0,
                            "cfg_scale_style": 5.0,
                            "cfg_scale_tag": 5.0,
                            "cfg_scale_speaker": 5.0,
                        },
                    },
                    "喘ぎ（v5タグ）": {
                        "mode": "moaning",
                        "pattern_mode": "v5_tag",
                        "prefix_tag": "[breathy, panting, aroused]",
                        "suffix_tag": "[soft exhale]",
                        "wrap_scope_tag": "",
                        "caption_override": "息を乱し、熱っぽく潤んだ響きで、快感に声を震わせながら喘ぐように話す。",
                        "recommended_params": {
                            "apply_note_transforms": True,
                            "truncation_factor": 0.90,
                            "duration_scale": 1.05,
                            "cfg_scale_text": 3.0,
                            "cfg_scale_voice": 3.0,
                            "cfg_scale_style": 5.5,
                            "cfg_scale_tag": 6.0,
                            "cfg_scale_speaker": 5.0,
                        },
                    },
                    "おほ声（v5強吐息）": {
                        "mode": "oho",
                        "pattern_mode": "v5_tag",
                        "preserve_expressive_marks": True,
                        "prefix_tag": "[heavy breathing, trembling, ecstatic moan]",
                        "suffix_tag": "[shaky exhale]",
                        "wrap_scope_tag": "",
                        "caption_override": "喉を鳴らす太めの吐息と熱っぽいうめきを混ぜ、呂律が回らないように力なく喘ぐように話す。",
                        "recommended_params": {
                            "apply_note_transforms": True,
                            "truncation_factor": 0.95,
                            "duration_scale": 1.05,
                            "cfg_scale_text": 3.0,
                            "cfg_scale_voice": 3.0,
                            "cfg_scale_style": 7.0,
                            "cfg_scale_tag": 7.0,
                            "cfg_scale_speaker": 4.5,
                        },
                    },
                    "囁き（耳元）": {
                        "mode": "normal",
                        "pattern_mode": "v5_tag",
                        "prefix_tag": "[intimate, soft breathy]",
                        "suffix_tag": "",
                        "wrap_scope_tag": "whisper",
                        "caption_override": "耳元で囁くような、近い距離感の吐息混じりの声で優しく話す。",
                    },
                    "タグなし（そのまま）": {
                        "mode": "normal",
                        "pattern_mode": "raw",
                        "prefix_tag": "",
                        "suffix_tag": "",
                        "wrap_scope_tag": "",
                        "caption_override": "",
                    },
                },
            },
        )


def _read_yaml_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def load_user_dictionaries(config_dir: str | Path) -> UserDictionaries:
    """Load R18 dictionaries and caption presets from YAML files."""
    cdir = Path(config_dir)
    defaults = UserDictionaries.default()

    rep_data = _read_yaml_safe(cdir / "replacement_table.yaml")
    raw_rep = rep_data.get("replacements", {})
    replacements: dict[str, str] = {}
    if isinstance(raw_rep, dict):
        for k, v in raw_rep.items():
            if k is not None and v is not None and str(k).strip():
                replacements[str(k)] = str(v)

    lex_data = _read_yaml_safe(cdir / "moaning_lexicon.yaml")
    raw_terms = lex_data.get("terms", [])
    lexicon = [str(t).strip() for t in raw_terms if str(t).strip()] if isinstance(raw_terms, list) else []

    sym_data = _read_yaml_safe(cdir / "ignore_symbols.yaml")
    raw_syms = sym_data.get("symbols")
    if isinstance(raw_syms, list):
        symbols = [str(s) for s in raw_syms if str(s)]
    else:
        symbols = list(defaults.ignore_symbols)

    v5_style_path = cdir / "style_presets_v5.yaml"
    cap_data = _read_yaml_safe(v5_style_path) if v5_style_path.is_file() else _read_yaml_safe(cdir / "caption_presets.yaml")
    captions: dict[str, Any] = {
        k: (dict(v) if isinstance(v, dict) else v)
        for k, v in defaults.caption_presets.items()
    }
    if cap_data:
        for k, v in cap_data.items():
            if k in ("oneshot_style_presets", "moaning_caption_templates") and isinstance(v, dict):
                merged = dict(captions.get(k) or {})
                for sub_k, sub_v in v.items():
                    if isinstance(sub_v, dict) and isinstance(merged.get(sub_k), dict):
                        merged_sub = dict(merged[sub_k])
                        merged_sub.update(sub_v)
                        merged[sub_k] = merged_sub
                    else:
                        merged[sub_k] = sub_v
                captions[k] = merged
            else:
                captions[k] = v

    return UserDictionaries(
        replacement_table=replacements,
        moaning_lexicon=lexicon,
        ignore_symbols=symbols,
        caption_presets=captions,
    )


def save_user_dictionaries(config_dir: str | Path, dicts: UserDictionaries) -> None:
    """Persist edited dictionaries back to Google Drive config directory."""
    cdir = Path(config_dir)
    cdir.mkdir(parents=True, exist_ok=True)

    (cdir / "replacement_table.yaml").write_text(
        yaml.safe_dump(
            {"replacements": dicts.replacement_table},
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (cdir / "moaning_lexicon.yaml").write_text(
        yaml.safe_dump(
            {"terms": dicts.moaning_lexicon},
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (cdir / "ignore_symbols.yaml").write_text(
        yaml.safe_dump(
            {"symbols": dicts.ignore_symbols},
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (cdir / "style_presets_v5.yaml").write_text(
        yaml.safe_dump(
            dicts.caption_presets,
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def compute_chunk_cache_key(
    *,
    speaker: str,
    text: str,
    caption: str,
    seed: int,
    truncation_factor: float | None,
    checkpoint: str,
    ref_fingerprint: str = "",
    duration_scale: float = 1.0,
    num_steps: int | None = None,
    cfg_scale_text: float = 3.0,
    cfg_scale_caption: float = 3.0,
    cfg_scale_speaker: float = 5.0,
    voice_caption: str = "",
    style_caption: str = "",
    cfg_scale_voice: float = 3.0,
    cfg_scale_style: float = 5.0,
    cfg_scale_tag: float = 5.0,
) -> str:
    """Deterministic cache key for idempotent chunk generation (note Section 7 + v5 controls)."""
    parts = [
        checkpoint,
        speaker,
        ref_fingerprint,
        caption,
        str(seed),
        "" if truncation_factor is None else f"{truncation_factor:.4f}",
        text,
    ]
    effective_steps = int(num_steps) if (num_steps is not None and int(num_steps) > 0) else None
    has_custom_synth = (
        abs(float(duration_scale) - 1.0) > 1e-6
        or effective_steps is not None
        or abs(float(cfg_scale_text) - 3.0) > 1e-6
        or abs(float(cfg_scale_caption) - 3.0) > 1e-6
        or abs(float(cfg_scale_speaker) - 5.0) > 1e-6
    )
    if has_custom_synth:
        parts.extend(
            [
                f"dur={float(duration_scale):.4f}",
                f"steps={'' if effective_steps is None else effective_steps}",
                f"cfgt={float(cfg_scale_text):.4f}",
                f"cfgc={float(cfg_scale_caption):.4f}",
                f"cfgs={float(cfg_scale_speaker):.4f}",
            ]
        )
    has_v5_controls = (
        bool(voice_caption.strip())
        or bool(style_caption.strip())
        or abs(float(cfg_scale_voice) - 3.0) > 1e-6
        or abs(float(cfg_scale_style) - 5.0) > 1e-6
        or abs(float(cfg_scale_tag) - 5.0) > 1e-6
    )
    if has_v5_controls:
        parts.extend(
            [
                f"vcap={voice_caption.strip()}",
                f"scap={style_caption.strip()}",
                f"cfgv={float(cfg_scale_voice):.4f}",
                f"cfgst={float(cfg_scale_style):.4f}",
                f"cfgtag={float(cfg_scale_tag):.4f}",
            ]
        )
    payload = "|".join(parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def get_batch_project_dir(layout: DriveLayout, project_name: str) -> Path:
    """Return (and create) persistent batch output folder for a project."""
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in project_name).strip("_")
    safe = safe or "untitled_project"
    pdir = layout.batch_outputs / safe
    (pdir / "chunks").mkdir(parents=True, exist_ok=True)
    return pdir

