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


@dataclass(frozen=True)
class DriveLayout:
    """Canonical directory layout inside Google Drive (or local staging directory)."""

    root: Path
    hf_cache: Path
    env_cache: Path
    presets: Path
    setting_presets: Path
    config: Path
    projects: Path
    outputs: Path
    oneshot_outputs: Path
    batch_outputs: Path

    @classmethod
    def from_root(cls, root: str | Path) -> DriveLayout:
        base = Path(root).expanduser().resolve()
        outputs = base / "outputs"
        return cls(
            root=base,
            hf_cache=base / "hf_cache",
            env_cache=base / "env_cache",
            presets=base / "presets",
            setting_presets=base / "setting_presets",
            config=base / "config",
            projects=base / "projects",
            outputs=outputs,
            oneshot_outputs=outputs / "oneshot",
            batch_outputs=outputs / "batches",
        )


def ensure_layout(
    root: str | Path,
    *,
    template_dir: str | Path | None = None,
) -> DriveLayout:
    """Create persistent directory tree and seed missing config files from safe templates."""
    layout = DriveLayout.from_root(root)
    for folder in (
        layout.root,
        layout.hf_cache,
        layout.env_cache,
        layout.presets,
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
                "default_normal_caption": "若い女性の声。落ち着いた自然なトーンで、近い距離感で話す。",
                "moaning_caption_templates": {
                    "common": "若い女性の声。息を乱し、熱っぽく潤んだ響きで、快感に声を震わせながら喘ぐように話す。",
                    "husky": "若い女性の声。中くらいからやや低め。掠れた息づかいが混じり、震える声で、抑えきれない喘ぎを漏らすように話す。",
                    "oho_mature": "成熟した女性の声。やや低めで掠れて濁った声質。喉を鳴らす太めの吐息と熱っぽいうめきを混ぜ、呂律が回らないように力なく喘ぐように話す。",
                },
                "oneshot_style_presets": {
                    "通常": {
                        "mode": "normal",
                        "pattern_mode": "normal",
                        "prefix_emoji": "",
                        "suffix_emoji": "",
                        "caption_override": "",
                        "recommended_params": {
                            "apply_note_transforms": True,
                            "truncation_factor": 0.85,
                            "duration_scale": 1.0,
                            "cfg_scale_text": 3.0,
                            "cfg_scale_caption": 3.0,
                            "cfg_scale_speaker": 5.0,
                        },
                    },
                    "喘ぎ（パターンC）": {
                        "mode": "moaning",
                        "pattern_mode": "moaning_c",
                        "prefix_emoji": "🥵",
                        "suffix_emoji": "🥵",
                        "caption_override": "",
                        "recommended_params": {
                            "apply_note_transforms": True,
                            "truncation_factor": 0.85,
                            "duration_scale": 1.0,
                            "cfg_scale_text": 3.0,
                            "cfg_scale_caption": 3.0,
                            "cfg_scale_speaker": 5.0,
                        },
                    },
                    "おほ声（ハイブリッドE型）": {
                        "mode": "oho",
                        "pattern_mode": "oho_hybrid",
                        "preserve_expressive_marks": True,
                        "prefix_emoji": "💥🥵",
                        "suffix_emoji": "💥🥵",
                        "caption_override": "成熟した女性の声。やや低めで掠れて濁った声質。喉を鳴らす太めの吐息と熱っぽいうめきを混ぜ、呂律が回らないように力なく喘ぐように話す。",
                        "recommended_params": {
                            "apply_note_transforms": True,
                            "truncation_factor": 0.95,
                            "duration_scale": 1.0,
                            "cfg_scale_text": 3.0,
                            "cfg_scale_caption": 7.0,
                            "cfg_scale_speaker": 5.0,
                        },
                    },
                    "おほ声（高音キャラ補正）": {
                        "mode": "oho",
                        "pattern_mode": "oho_hybrid",
                        "preserve_expressive_marks": True,
                        "prefix_emoji": "💥🥵",
                        "suffix_emoji": "💥🥵",
                        "caption_override": "成熟した女性の声。やや低めで掠れて濁った声質。喉を鳴らす太めの吐息と熱っぽいうめきを混ぜ、呂律が回らないように力なく喘ぐように話す。",
                        "recommended_params": {
                            "apply_note_transforms": True,
                            "truncation_factor": 0.98,
                            "duration_scale": 1.05,
                            "cfg_scale_text": 3.0,
                            "cfg_scale_caption": 9.5,
                            "cfg_scale_speaker": 3.5,
                        },
                    },
                    "囁き（耳元）": {
                        "mode": "normal",
                        "pattern_mode": "normal",
                        "prefix_emoji": "👂",
                        "suffix_emoji": "",
                        "caption_override": "若い女性の声。耳元でささやくような、近い距離感の吐息混じりの声で話す。",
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

    cap_data = _read_yaml_safe(cdir / "caption_presets.yaml")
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
    (cdir / "caption_presets.yaml").write_text(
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
) -> str:
    """Deterministic cache key for idempotent chunk generation (note Section 7)."""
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
    payload = "|".join(parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def get_batch_project_dir(layout: DriveLayout, project_name: str) -> Path:
    """Return (and create) persistent batch output folder for a project."""
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in project_name).strip("_")
    safe = safe or "untitled_project"
    pdir = layout.batch_outputs / safe
    (pdir / "chunks").mkdir(parents=True, exist_ok=True)
    return pdir

