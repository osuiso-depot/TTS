"""Original-character setting presets combining a base VoicePreset with synthesis parameters."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .preset_manager import (
    DEFAULT_MOANING_CAPTION,
    DEFAULT_NORMAL_CAPTION,
    PresetManager,
    VoicePreset,
)
from .script_spec.schema import SpeakerSpec

SETTING_REF_PREFIX = "setting:"
VOICE_REF_PREFIX = "voice:"


def _slugify_setting_id(value: str) -> str:
    slug = re.sub(r"[^0-9a-zA-Z\u3040-\u9fff_-]+", "_", value.strip()).strip("_")
    return slug or "character_setting"


V4_TO_V5_STYLE_MAP: dict[str, str] = {
    "通常": "通常",
    "喘ぎ（パターンC）": "喘ぎ（v5タグ）",
    "おほ声（ハイブリッドE型）": "おほ声（v5強吐息）",
    "おほ声（高音キャラ補正）": "おほ声（v5強吐息）",
    "囁き（耳元）": "囁き（耳元）",
    "吐息・脱力": "吐息・脱力",
    "くすくす笑い": "くすくす笑い",
}


@dataclass
class SettingPreset:
    """Persistent character voice-acting setting preset stored in engines/v5/setting_presets/<setting_id>.json.

    Clearly separated from VoicePreset (reference audio assets & base template defaults),
    a SettingPreset references a base VoicePreset (or uses voice_caption for voice design)
    and captures all tuned one-shot & batch synthesis parameters.
    """

    setting_id: str
    display_name: str
    voice_preset_id: str | None = None
    style_name: str = "通常"
    apply_note_transforms: bool = True
    voice_caption: str = ""
    normal_caption: str = DEFAULT_NORMAL_CAPTION
    moaning_caption: str = DEFAULT_MOANING_CAPTION
    caption_override: str = ""
    seed: int = 42
    truncation_factor: float = 0.85
    duration_scale: float = 1.0
    num_steps: int = 0
    cfg_scale_text: float = 3.0
    cfg_scale_caption: float = 3.0
    cfg_scale_voice: float = 3.0
    cfg_scale_style: float = 5.0
    cfg_scale_tag: float = 5.0
    cfg_scale_speaker: float = 5.0
    engine_generation: str = "v5"
    notes: str = ""
    aliases: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SettingPreset:
        raw_voice = data.get("voice_preset_id")
        voice_id = str(raw_voice).strip() if raw_voice not in (None, "") else None
        raw_steps = data.get("num_steps", 0)
        raw_cfg_cap = float(data.get("cfg_scale_caption", 3.0))
        raw_cfg_style = data.get("cfg_scale_style")
        eff_cfg_style = float(raw_cfg_style) if raw_cfg_style is not None else 5.0
        return cls(
            setting_id=str(data["setting_id"]),
            display_name=str(data.get("display_name", data["setting_id"])),
            voice_preset_id=voice_id,
            style_name=str(data.get("style_name", "通常")),
            apply_note_transforms=bool(data.get("apply_note_transforms", True)),
            voice_caption=str(data.get("voice_caption", "")),
            normal_caption=str(data.get("normal_caption", DEFAULT_NORMAL_CAPTION)),
            moaning_caption=str(data.get("moaning_caption", DEFAULT_MOANING_CAPTION)),
            caption_override=str(data.get("caption_override", "")),
            seed=int(data.get("seed", 42)),
            truncation_factor=float(data.get("truncation_factor", 0.85)),
            duration_scale=float(data.get("duration_scale", 1.0)),
            num_steps=max(0, int(raw_steps or 0)),
            cfg_scale_text=float(data.get("cfg_scale_text", 3.0)),
            cfg_scale_caption=raw_cfg_cap,
            cfg_scale_voice=float(data.get("cfg_scale_voice", 3.0)),
            cfg_scale_style=eff_cfg_style,
            cfg_scale_tag=float(data.get("cfg_scale_tag", 5.0)),
            cfg_scale_speaker=float(data.get("cfg_scale_speaker", 5.0)),
            engine_generation=str(data.get("engine_generation", "v4")),
            notes=str(data.get("notes", "")),
            aliases=[str(a) for a in data.get("aliases", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary_line(self, voice_preset_manager: PresetManager | None = None) -> str:
        """Concise human-readable summary of voice base and key synthesis parameters."""
        voice_label = "参照なし (Voice Design)" if self.voice_caption.strip() else "参照なし"
        if self.voice_preset_id:
            if voice_preset_manager is not None:
                vp = voice_preset_manager.resolve_speaker(self.voice_preset_id)
                voice_label = vp.display_name if vp else f"不明({self.voice_preset_id})"
            else:
                voice_label = self.voice_preset_id
        steps_str = f"Steps={self.num_steps}" if self.num_steps > 0 else "Steps=既定"
        return (
            f"声: {voice_label} / 話速x{self.duration_scale:.2f} / Seed {self.seed} / "
            f"Trunc {self.truncation_factor:.2f} / {steps_str} / "
            f"CFG(T:{self.cfg_scale_text:.1f}/St:{self.cfg_scale_style:.1f}/Tag:{self.cfg_scale_tag:.1f}/Sp:{self.cfg_scale_speaker:.1f})"
        )


def voice_preset_to_speaker_spec(
    preset: VoicePreset,
    *,
    speaker_name: str | None = None,
) -> SpeakerSpec:
    """Convert a base VoicePreset (template defaults) into a ScriptJob SpeakerSpec."""
    return SpeakerSpec(
        name=speaker_name or preset.display_name,
        preset_id=preset.preset_id,
        setting_preset_id=None,
        normal_caption=preset.normal_caption,
        moaning_caption=preset.moaning_caption,
        default_seed=preset.default_seed,
        truncation_factor=preset.truncation_factor,
        duration_scale=preset.duration_scale,
        num_steps=preset.num_steps if preset.num_steps > 0 else None,
        cfg_scale_text=preset.cfg_scale_text,
        cfg_scale_caption=preset.cfg_scale_caption,
        cfg_scale_speaker=preset.cfg_scale_speaker,
    )


class SettingPresetManager:
    """Loads, creates, updates, and deletes SettingPreset JSON files under Drive/setting_presets."""

    def __init__(self, setting_presets_dir: str | Path) -> None:
        self.setting_presets_dir = Path(setting_presets_dir)
        self.setting_presets_dir.mkdir(parents=True, exist_ok=True)
        self._presets: dict[str, SettingPreset] = {}
        self._preset_files: dict[str, Path] = {}
        self.reload()

    def reload(self) -> list[SettingPreset]:
        """Scan setting_presets_dir/**/*.json (Drive nested-upload tolerant) and refresh registry."""
        found: dict[str, SettingPreset] = {}
        found_files: dict[str, Path] = {}
        if self.setting_presets_dir.is_dir():
            for path in sorted(self.setting_presets_dir.rglob("*.json")):
                if not path.is_file():
                    continue
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(raw, dict) or "setting_id" not in raw:
                        continue
                    preset = SettingPreset.from_dict(raw)
                except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
                found[preset.setting_id] = preset
                found_files[preset.setting_id] = path
        self._presets = found
        self._preset_files = found_files
        return self.list_presets()

    def list_presets(self) -> list[SettingPreset]:
        return sorted(
            self._presets.values(),
            key=lambda p: (p.display_name, p.setting_id),
        )

    def get_preset(self, setting_id: str) -> SettingPreset:
        clean = setting_id.removeprefix(SETTING_REF_PREFIX)
        if clean not in self._presets:
            raise KeyError(f"Setting preset not found: {setting_id}")
        return self._presets[clean]

    def resolve_preset(self, ref: str | None) -> SettingPreset | None:
        """Resolve by setting_id (with optional 'setting:' prefix), display_name, or aliases."""
        if not ref:
            return None
        key = ref.strip()
        if not key:
            return None
        if key.startswith(SETTING_REF_PREFIX):
            key = key[len(SETTING_REF_PREFIX) :]
        if key in self._presets:
            return self._presets[key]
        for p in self._presets.values():
            if key == p.display_name or key in p.aliases:
                return p
        return None

    def find_by_display_name(self, display_name: str) -> SettingPreset | None:
        target = display_name.strip()
        if not target:
            return None
        for p in self._presets.values():
            if p.display_name.strip() == target:
                return p
        return None

    def preset_file(self, setting_id: str) -> Path:
        return self._preset_files.get(setting_id, self.setting_presets_dir / f"{setting_id}.json")

    def _next_unique_id(self, display_name: str) -> str:
        base_id = _slugify_setting_id(display_name)
        candidate = base_id
        suffix = 2
        while candidate in self._presets or (self.setting_presets_dir / f"{candidate}.json").exists():
            candidate = f"{base_id}_{suffix}"
            suffix += 1
        return candidate

    def save_preset(self, preset: SettingPreset) -> SettingPreset:
        """Persist a SettingPreset JSON file to Drive and update the in-memory registry."""
        self.setting_presets_dir.mkdir(parents=True, exist_ok=True)
        path = self.preset_file(preset.setting_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(preset.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._presets[preset.setting_id] = preset
        self._preset_files[preset.setting_id] = path
        return preset

    def create_from_voice_preset(
        self,
        voice_preset: VoicePreset,
        *,
        display_name: str | None = None,
        notes: str = "",
    ) -> SettingPreset:
        """Create and persist a new SettingPreset initialized from a base VoicePreset template."""
        clean_name = (display_name or "").strip() or f"{voice_preset.speaker_name}（カスタム設定）"
        setting_id = self._next_unique_id(clean_name)
        preset = SettingPreset(
            setting_id=setting_id,
            display_name=clean_name,
            voice_preset_id=voice_preset.preset_id,
            style_name="通常",
            apply_note_transforms=True,
            normal_caption=voice_preset.normal_caption,
            moaning_caption=voice_preset.moaning_caption,
            caption_override="",
            seed=voice_preset.default_seed,
            truncation_factor=voice_preset.truncation_factor,
            duration_scale=voice_preset.duration_scale,
            num_steps=voice_preset.num_steps,
            cfg_scale_text=voice_preset.cfg_scale_text,
            cfg_scale_caption=voice_preset.cfg_scale_caption,
            cfg_scale_speaker=voice_preset.cfg_scale_speaker,
            notes=notes.strip(),
        )
        return self.save_preset(preset)

    def upsert_preset(
        self,
        *,
        display_name: str,
        voice_preset_id: str | None,
        style_name: str = "通常",
        apply_note_transforms: bool = True,
        voice_caption: str | None = None,
        normal_caption: str | None = None,
        moaning_caption: str | None = None,
        caption_override: str = "",
        seed: int = 42,
        truncation_factor: float = 0.85,
        duration_scale: float = 1.0,
        num_steps: int = 0,
        cfg_scale_text: float = 3.0,
        cfg_scale_caption: float = 3.0,
        cfg_scale_voice: float = 3.0,
        cfg_scale_style: float = 5.0,
        cfg_scale_tag: float = 5.0,
        cfg_scale_speaker: float = 5.0,
        notes: str | None = None,
        setting_id: str | None = None,
        overwrite_same_name: bool = True,
        voice_preset_manager: PresetManager | None = None,
    ) -> tuple[SettingPreset, bool]:
        """Create or update a SettingPreset. Returns (saved_preset, created_new)."""
        clean_name = display_name.strip()
        if not clean_name:
            raise ValueError("設定プリセット名を入力してください。")

        existing: SettingPreset | None = None
        if setting_id and setting_id.strip():
            existing = self.resolve_preset(setting_id)
        elif overwrite_same_name:
            existing = self.find_by_display_name(clean_name)

        base_voice = (
            voice_preset_manager.resolve_speaker(voice_preset_id)
            if (voice_preset_manager is not None and voice_preset_id)
            else None
        )

        # Resolve normal/moaning captions with sensible fallbacks
        eff_normal = (
            normal_caption.strip()
            if normal_caption is not None
            else (
                existing.normal_caption
                if existing is not None
                else (base_voice.normal_caption if base_voice is not None else DEFAULT_NORMAL_CAPTION)
            )
        )
        eff_moaning = (
            moaning_caption.strip()
            if moaning_caption is not None
            else (
                existing.moaning_caption
                if existing is not None
                else (base_voice.moaning_caption if base_voice is not None else DEFAULT_MOANING_CAPTION)
            )
        )
        eff_voice_cap = (
            voice_caption.strip()
            if voice_caption is not None
            else (existing.voice_caption if existing is not None else "")
        )
        eff_notes = (
            notes.strip()
            if notes is not None
            else (existing.notes if existing is not None else "")
        )

        created_new = existing is None
        target_id = existing.setting_id if existing is not None else self._next_unique_id(clean_name)
        aliases = list(existing.aliases) if existing is not None else []

        preset = SettingPreset(
            setting_id=target_id,
            display_name=clean_name,
            voice_preset_id=voice_preset_id.strip() if (voice_preset_id and voice_preset_id.strip()) else None,
            style_name=style_name or "通常",
            apply_note_transforms=bool(apply_note_transforms),
            voice_caption=eff_voice_cap,
            normal_caption=eff_normal,
            moaning_caption=eff_moaning,
            caption_override=(caption_override or "").strip(),
            seed=int(seed),
            truncation_factor=float(truncation_factor),
            duration_scale=float(duration_scale),
            num_steps=max(0, int(num_steps or 0)),
            cfg_scale_text=float(cfg_scale_text),
            cfg_scale_caption=float(cfg_scale_caption),
            cfg_scale_voice=float(cfg_scale_voice),
            cfg_scale_style=float(cfg_scale_style),
            cfg_scale_tag=float(cfg_scale_tag),
            cfg_scale_speaker=float(cfg_scale_speaker),
            engine_generation="v5",
            notes=eff_notes,
            aliases=aliases,
        )
        return self.save_preset(preset), created_new

    @staticmethod
    def list_legacy_presets(legacy_dir: str | Path) -> list[SettingPreset]:
        """Read-only scan of v4 setting_presets directory for safe v4 -> v5 migration."""
        ldir = Path(legacy_dir)
        if not ldir.is_dir():
            return []
        found: dict[str, SettingPreset] = {}
        for path in sorted(ldir.rglob("*.json")):
            if not path.is_file():
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict) or "setting_id" not in raw:
                    continue
                preset = SettingPreset.from_dict(raw)
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
            found[preset.setting_id] = preset
        return sorted(found.values(), key=lambda p: (p.display_name, p.setting_id))

    def import_from_legacy(
        self,
        legacy_preset: SettingPreset,
        *,
        new_display_name: str | None = None,
        overwrite_same_name: bool = False,
    ) -> tuple[SettingPreset, bool]:
        """Convert and copy a v4 SettingPreset into the v5 store without modifying the v4 file."""
        target_name = (new_display_name or "").strip() or legacy_preset.display_name
        mapped_style = V4_TO_V5_STYLE_MAP.get(legacy_preset.style_name, "通常")
        # Preserve intentionally raised v4 caption CFG (e.g. oho 7.0/9.5), otherwise use v5 default 5.0
        eff_style_cfg = (
            float(legacy_preset.cfg_scale_caption)
            if abs(float(legacy_preset.cfg_scale_caption) - 3.0) > 1e-6
            else 5.0
        )
        migrated_note = legacy_preset.notes.strip()
        marker = "[v4インポート]"
        if marker not in migrated_note:
            migrated_note = f"{marker} {migrated_note}".strip()

        return self.upsert_preset(
            display_name=target_name,
            voice_preset_id=legacy_preset.voice_preset_id,
            style_name=mapped_style,
            apply_note_transforms=legacy_preset.apply_note_transforms,
            voice_caption="",
            normal_caption=legacy_preset.normal_caption,
            moaning_caption=legacy_preset.moaning_caption,
            caption_override=legacy_preset.caption_override,
            seed=legacy_preset.seed,
            truncation_factor=legacy_preset.truncation_factor,
            duration_scale=legacy_preset.duration_scale,
            num_steps=legacy_preset.num_steps,
            cfg_scale_text=legacy_preset.cfg_scale_text,
            cfg_scale_caption=legacy_preset.cfg_scale_caption,
            cfg_scale_voice=3.0,
            cfg_scale_style=eff_style_cfg,
            cfg_scale_tag=5.0,
            cfg_scale_speaker=legacy_preset.cfg_scale_speaker,
            notes=migrated_note,
            overwrite_same_name=overwrite_same_name,
        )

    def import_all_from_legacy(
        self,
        legacy_dir: str | Path,
        *,
        overwrite_same_name: bool = False,
    ) -> tuple[list[SettingPreset], list[str]]:
        """Batch-import v4 setting presets into v5 store. Returns (imported, skipped_names)."""
        legacy_list = self.list_legacy_presets(legacy_dir)
        imported: list[SettingPreset] = []
        skipped: list[str] = []
        for lp in legacy_list:
            if not overwrite_same_name and self.find_by_display_name(lp.display_name) is not None:
                skipped.append(lp.display_name)
                continue
            saved, _ = self.import_from_legacy(lp, overwrite_same_name=overwrite_same_name)
            imported.append(saved)
        return imported, skipped

    def delete_preset(self, setting_id: str) -> bool:
        """Delete a SettingPreset file from Drive and remove from registry."""
        clean = setting_id.removeprefix(SETTING_REF_PREFIX)
        if clean not in self._presets:
            return False
        path = self._preset_files.pop(clean, self.setting_presets_dir / f"{clean}.json")
        self._presets.pop(clean, None)
        if path.is_file():
            path.unlink()
        return True

    def dropdown_choices(
        self,
        voice_preset_manager: PresetManager | None = None,
        *,
        include_empty: bool = False,
        empty_label: str = "（未選択：手動 / ベース音声設定）",
    ) -> list[tuple[str, str]]:
        """Return Gradio dropdown (label, setting_id) choices."""
        choices: list[tuple[str, str]] = []
        if include_empty:
            choices.append((empty_label, ""))
        for p in self.list_presets():
            voice_label = "参照なし"
            if p.voice_preset_id:
                if voice_preset_manager is not None:
                    vp = voice_preset_manager.resolve_speaker(p.voice_preset_id)
                    voice_label = vp.display_name if vp else f"不明:{p.voice_preset_id}"
                else:
                    voice_label = p.voice_preset_id
            label = f"⭐ {p.display_name}（声: {voice_label} / 話速x{p.duration_scale:.2f} / Seed {p.seed}）"
            choices.append((label, p.setting_id))
        return choices

    def to_speaker_spec(
        self,
        preset: SettingPreset,
        voice_preset_manager: PresetManager | None = None,
        *,
        speaker_name: str | None = None,
    ) -> SpeakerSpec:
        """Convert a SettingPreset into a SpeakerSpec for novel/script batch synthesis."""
        base_voice = (
            voice_preset_manager.resolve_speaker(preset.voice_preset_id)
            if (voice_preset_manager is not None and preset.voice_preset_id)
            else None
        )
        normal_cap = (
            preset.normal_caption.strip()
            or (base_voice.normal_caption if base_voice else DEFAULT_NORMAL_CAPTION)
        )
        moaning_cap = (
            preset.moaning_caption.strip()
            or (base_voice.moaning_caption if base_voice else DEFAULT_MOANING_CAPTION)
        )
        return SpeakerSpec(
            name=speaker_name or preset.display_name,
            preset_id=preset.voice_preset_id,
            setting_preset_id=preset.setting_id,
            normal_caption=normal_cap,
            moaning_caption=moaning_cap,
            default_seed=preset.seed,
            truncation_factor=preset.truncation_factor,
            duration_scale=preset.duration_scale,
            num_steps=preset.num_steps if preset.num_steps > 0 else None,
            cfg_scale_text=preset.cfg_scale_text,
            cfg_scale_caption=preset.cfg_scale_caption,
            cfg_scale_speaker=preset.cfg_scale_speaker,
        )


def unified_speaker_choices(
    preset_manager: PresetManager,
    setting_preset_manager: SettingPresetManager | None = None,
) -> list[tuple[str, str]]:
    """Build combined Gradio dropdown choices listing SettingPresets first, then base VoicePresets."""
    choices: list[tuple[str, str]] = []
    if setting_preset_manager is not None:
        for sp in setting_preset_manager.list_presets():
            vp = (
                preset_manager.resolve_speaker(sp.voice_preset_id)
                if sp.voice_preset_id
                else None
            )
            voice_label = vp.display_name if vp else (sp.voice_preset_id or "参照なし")
            label = f"⭐ [設定] {sp.display_name}（声: {voice_label} / 話速x{sp.duration_scale:.2f}）"
            choices.append((label, f"{SETTING_REF_PREFIX}{sp.setting_id}"))

    for vp in preset_manager.list_presets():
        label = f"🎤 [音声] {vp.display_name} ({len(vp.clips)}本 / {vp.total_duration_sec:.0f}秒)"
        choices.append((label, f"{VOICE_REF_PREFIX}{vp.preset_id}"))
    return choices


def resolve_unified_speaker_ref(
    ref: str | None,
    preset_manager: PresetManager,
    setting_preset_manager: SettingPresetManager | None = None,
    *,
    speaker_name: str | None = None,
) -> tuple[str, SpeakerSpec] | None:
    """Resolve a unified speaker reference ('setting:<id>', 'voice:<id>', or raw name/ID) to (name, SpeakerSpec)."""
    if not ref or not ref.strip():
        return None
    raw = ref.strip()

    if raw.startswith(SETTING_REF_PREFIX):
        if setting_preset_manager is None:
            return None
        sp = setting_preset_manager.resolve_preset(raw)
        if sp is None:
            return None
        spec = setting_preset_manager.to_speaker_spec(
            sp, preset_manager, speaker_name=speaker_name or sp.display_name
        )
        return spec.name, spec

    if raw.startswith(VOICE_REF_PREFIX):
        vp = preset_manager.resolve_speaker(raw[len(VOICE_REF_PREFIX) :])
        if vp is None:
            return None
        spec = voice_preset_to_speaker_spec(vp, speaker_name=speaker_name or vp.display_name)
        return spec.name, spec

    # Unprefixed lookup: prefer SettingPreset if matched, else fall back to VoicePreset
    if setting_preset_manager is not None:
        sp = setting_preset_manager.resolve_preset(raw)
        if sp is not None:
            spec = setting_preset_manager.to_speaker_spec(
                sp, preset_manager, speaker_name=speaker_name or sp.display_name
            )
            return spec.name, spec

    vp = preset_manager.resolve_speaker(raw)
    if vp is not None:
        spec = voice_preset_to_speaker_spec(vp, speaker_name=speaker_name or vp.display_name)
        return spec.name, spec

    return None
