"""Voice preset management and DACVAE precomputed latent (.pt) caching."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .audio_io import get_audio_duration

DEFAULT_NORMAL_CAPTION = "若い女性の声。落ち着いた自然なトーンで、近い距離感で話す。"
DEFAULT_MOANING_CAPTION = (
    "若い女性の声。息を乱し、熱っぽく潤んだ響きで、快感に声を震わせながら喘ぐように話す。"
)


class LatentEncoderProtocol(Protocol):
    """Minimal protocol required to precompute a reference latent .pt file."""

    codec_repo: str

    def encode_reference_clips(
        self,
        clip_paths: list[Path],
        output_latent_path: Path,
        *,
        max_ref_seconds: float = 120.0,
    ) -> Path:
        ...


@dataclass
class VoicePreset:
    """Single character voice preset stored in presets/<preset_id>/preset.json."""

    preset_id: str
    display_name: str
    game_title: str
    speaker_name: str
    clips: list[str] = field(default_factory=list)
    total_duration_sec: float = 0.0
    normal_caption: str = DEFAULT_NORMAL_CAPTION
    moaning_caption: str = DEFAULT_MOANING_CAPTION
    default_seed: int = 42
    truncation_factor: float = 0.85
    duration_scale: float = 1.0
    num_steps: int = 0
    cfg_scale_text: float = 3.0
    cfg_scale_caption: float = 3.0
    cfg_scale_speaker: float = 5.0
    source_type: str = "curated"
    notes: str = ""
    aliases: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VoicePreset:
        return cls(
            preset_id=str(data["preset_id"]),
            display_name=str(data.get("display_name", data["preset_id"])),
            game_title=str(data.get("game_title", "Custom")),
            speaker_name=str(data.get("speaker_name", data["preset_id"])),
            clips=[str(c) for c in data.get("clips", [])],
            total_duration_sec=float(data.get("total_duration_sec", 0.0)),
            normal_caption=str(data.get("normal_caption", DEFAULT_NORMAL_CAPTION)),
            moaning_caption=str(data.get("moaning_caption", DEFAULT_MOANING_CAPTION)),
            default_seed=int(data.get("default_seed", 42)),
            truncation_factor=float(data.get("truncation_factor", 0.85)),
            duration_scale=float(data.get("duration_scale", 1.0)),
            num_steps=int(data.get("num_steps", 0) or 0),
            cfg_scale_text=float(data.get("cfg_scale_text", 3.0)),
            cfg_scale_caption=float(data.get("cfg_scale_caption", 3.0)),
            cfg_scale_speaker=float(data.get("cfg_scale_speaker", 5.0)),
            source_type=str(data.get("source_type", "curated")),
            notes=str(data.get("notes", "")),
            aliases=[str(a) for a in data.get("aliases", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^0-9a-zA-Z\u3040-\u9fff_-]+", "_", value.strip()).strip("_")
    return slug or "custom_voice"


class PresetManager:
    """Loads, updates, caches DACVAE latents, and adds voice presets under a Drive presets folder."""

    def __init__(self, presets_dir: str | Path) -> None:
        self.presets_dir = Path(presets_dir)
        self.presets_dir.mkdir(parents=True, exist_ok=True)
        self._presets: dict[str, VoicePreset] = {}
        self._preset_dirs: dict[str, Path] = {}
        self.reload()

    def reload(self) -> list[VoicePreset]:
        """Scan presets_dir/**/preset.json (tolerant of nested Drive uploads) and refresh registry."""
        found: dict[str, VoicePreset] = {}
        found_dirs: dict[str, Path] = {}
        if self.presets_dir.is_dir():
            for meta_path in sorted(self.presets_dir.rglob("preset.json")):
                if not meta_path.is_file():
                    continue
                try:
                    raw = json.loads(meta_path.read_text(encoding="utf-8"))
                    preset = VoicePreset.from_dict(raw)
                except (OSError, json.JSONDecodeError, KeyError, TypeError):
                    continue
                found[preset.preset_id] = preset
                found_dirs[preset.preset_id] = meta_path.parent
        self._presets = found
        self._preset_dirs = found_dirs
        return self.list_presets()

    def list_presets(self) -> list[VoicePreset]:
        return sorted(
            self._presets.values(),
            key=lambda p: (p.game_title, p.speaker_name, p.preset_id),
        )

    def dropdown_choices(self) -> list[tuple[str, str]]:
        """Return Gradio dropdown (label, preset_id) choices."""
        choices: list[tuple[str, str]] = []
        for p in self.list_presets():
            label = f"{p.display_name} ({len(p.clips)}本 / {p.total_duration_sec:.0f}秒)"
            choices.append((label, p.preset_id))
        return choices

    def get_preset(self, preset_id: str) -> VoicePreset:
        if preset_id not in self._presets:
            raise KeyError(f"Voice preset not found: {preset_id}")
        return self._presets[preset_id]

    def resolve_speaker(self, speaker_ref: str) -> VoicePreset | None:
        """Resolve by preset_id, display_name, speaker_name, or aliases."""
        key = speaker_ref.strip()
        if not key:
            return None
        if key in self._presets:
            return self._presets[key]
        for p in self._presets.values():
            if key == p.display_name or key == p.speaker_name or key in p.aliases:
                return p
        return None

    def preset_dir(self, preset_id: str) -> Path:
        return self._preset_dirs.get(preset_id, self.presets_dir / preset_id)

    def get_clip_paths(self, preset_id: str) -> list[Path]:
        preset = self.get_preset(preset_id)
        pdir = self.preset_dir(preset_id)
        resolved: list[Path] = []
        for rel in preset.clips:
            path = (pdir / rel).resolve()
            if path.is_file():
                resolved.append(path)
        return resolved

    def get_preview_clip(self, preset_id: str) -> Path | None:
        clips = self.get_clip_paths(preset_id)
        return clips[0] if clips else None

    def compute_clips_fingerprint(self, preset_id: str) -> str:
        clips = self.get_clip_paths(preset_id)
        h = hashlib.sha256()
        for clip in clips:
            stat = clip.stat()
            h.update(f"{clip.name}:{stat.st_size}:{int(stat.st_mtime)};".encode())
        return h.hexdigest()[:16]

    def latent_path(self, preset_id: str) -> Path:
        return self.preset_dir(preset_id) / "latent.pt"

    def latent_meta_path(self, preset_id: str) -> Path:
        return self.preset_dir(preset_id) / "latent.meta.json"

    def has_valid_latent(self, preset_id: str, codec_repo: str) -> bool:
        lpath = self.latent_path(preset_id)
        mpath = self.latent_meta_path(preset_id)
        if not (lpath.is_file() and mpath.is_file()):
            return False
        try:
            meta = json.loads(mpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return (
            meta.get("codec_repo") == codec_repo
            and meta.get("clips_fingerprint") == self.compute_clips_fingerprint(preset_id)
        )

    def ensure_latent(
        self,
        preset_id: str,
        encoder: LatentEncoderProtocol,
        *,
        force: bool = False,
        max_ref_seconds: float = 120.0,
    ) -> Path:
        """Return cached DACVAE .pt latent path, encoding and saving to Drive if missing/stale."""
        if not force and self.has_valid_latent(preset_id, encoder.codec_repo):
            return self.latent_path(preset_id)

        clips = self.get_clip_paths(preset_id)
        if not clips:
            raise FileNotFoundError(f"No reference clips found for preset '{preset_id}'.")

        lpath = self.latent_path(preset_id)
        encoder.encode_reference_clips(clips, lpath, max_ref_seconds=max_ref_seconds)
        meta = {
            "preset_id": preset_id,
            "codec_repo": encoder.codec_repo,
            "clips_fingerprint": self.compute_clips_fingerprint(preset_id),
            "clip_count": len(clips),
            "max_ref_seconds": max_ref_seconds,
        }
        self.latent_meta_path(preset_id).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return lpath

    def update_preset(
        self,
        preset_id: str,
        *,
        display_name: str | None = None,
        normal_caption: str | None = None,
        moaning_caption: str | None = None,
        default_seed: int | None = None,
        truncation_factor: float | None = None,
        duration_scale: float | None = None,
        num_steps: int | None = None,
        cfg_scale_text: float | None = None,
        cfg_scale_caption: float | None = None,
        cfg_scale_speaker: float | None = None,
        notes: str | None = None,
    ) -> VoicePreset:
        """Persist edits to a base voice preset's captions, seed, template params, or metadata."""
        preset = self.get_preset(preset_id)
        if display_name is not None and display_name.strip():
            preset.display_name = display_name.strip()
        if normal_caption is not None:
            preset.normal_caption = normal_caption.strip()
        if moaning_caption is not None:
            preset.moaning_caption = moaning_caption.strip()
        if default_seed is not None:
            preset.default_seed = int(default_seed)
        if truncation_factor is not None:
            preset.truncation_factor = float(truncation_factor)
        if duration_scale is not None:
            preset.duration_scale = float(duration_scale)
        if num_steps is not None:
            preset.num_steps = max(0, int(num_steps))
        if cfg_scale_text is not None:
            preset.cfg_scale_text = float(cfg_scale_text)
        if cfg_scale_caption is not None:
            preset.cfg_scale_caption = float(cfg_scale_caption)
        if cfg_scale_speaker is not None:
            preset.cfg_scale_speaker = float(cfg_scale_speaker)
        if notes is not None:
            preset.notes = notes.strip()

        meta_path = self.preset_dir(preset_id) / "preset.json"
        meta_path.write_text(
            json.dumps(preset.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._presets[preset_id] = preset
        return preset

    def create_custom_preset(
        self,
        *,
        speaker_name: str,
        game_title: str,
        audio_files: list[str | Path],
        normal_caption: str = DEFAULT_NORMAL_CAPTION,
        moaning_caption: str = DEFAULT_MOANING_CAPTION,
        default_seed: int = 42,
    ) -> VoicePreset:
        """Create a new persistent preset from user-uploaded audio files."""
        if not speaker_name.strip():
            raise ValueError("話者名を入力してください。")
        if not audio_files:
            raise ValueError("参照音声ファイルを1つ以上アップロードしてください。")

        base_id = _slugify(f"{game_title}_{speaker_name}")
        preset_id = base_id
        suffix = 2
        while preset_id in self._presets or (self.presets_dir / preset_id).exists():
            preset_id = f"{base_id}_{suffix}"
            suffix += 1

        pdir = self.preset_dir(preset_id)
        clips_dir = pdir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        rel_clips: list[str] = []
        total_sec = 0.0
        for idx, file_path in enumerate(audio_files, start=1):
            src = Path(file_path)
            if not src.is_file():
                continue
            dst_name = f"clip_{idx:02d}{src.suffix.lower() or '.wav'}"
            dst = clips_dir / dst_name
            shutil.copy2(src, dst)
            rel_clips.append(f"clips/{dst_name}")
            try:
                total_sec += get_audio_duration(dst)
            except Exception:
                pass

        if not rel_clips:
            shutil.rmtree(pdir, ignore_errors=True)
            raise ValueError("有効な音声ファイルが見つかりませんでした。")

        clean_game = game_title.strip() or "Custom"
        clean_speaker = speaker_name.strip()
        preset = VoicePreset(
            preset_id=preset_id,
            display_name=f"[{clean_game}] {clean_speaker}",
            game_title=clean_game,
            speaker_name=clean_speaker,
            clips=rel_clips,
            total_duration_sec=round(total_sec, 1),
            normal_caption=normal_caption.strip() or DEFAULT_NORMAL_CAPTION,
            moaning_caption=moaning_caption.strip() or DEFAULT_MOANING_CAPTION,
            default_seed=int(default_seed),
            source_type="custom_upload",
        )
        (pdir / "preset.json").write_text(
            json.dumps(preset.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._presets[preset_id] = preset
        self._preset_dirs[preset_id] = pdir
        return preset
