"""Data models for the note.com Irodori-TTS novel-to-speech specification."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

SpanKind = Literal["line", "thought", "sfx", "narration"]
ScriptMode = Literal["r18_strict", "general_novel"]

DEFAULT_SEED = 42
DEFAULT_TRUNCATION_FACTOR = 0.85


@dataclass
class SpeakerSpec:
    """Speaker voice reference and normal/moaning caption specification (Section 0)."""

    name: str
    preset_id: str | None = None
    normal_caption: str = "若い女性の声。落ち着いた自然なトーンで、近い距離感で話す。"
    moaning_caption: str = (
        "若い女性の声。息を乱し、熱っぽく潤んだ響きで、快感に声を震わせながら喘ぐように話す。"
    )
    default_seed: int = DEFAULT_SEED
    sfx_seed: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SpeakerSpec:
        return cls(
            name=str(data["name"]),
            preset_id=data.get("preset_id"),
            normal_caption=str(data.get("normal_caption", cls.normal_caption)),
            moaning_caption=str(data.get("moaning_caption", cls.moaning_caption)),
            default_seed=int(data.get("default_seed", DEFAULT_SEED)),
            sfx_seed=int(data["sfx_seed"]) if data.get("sfx_seed") is not None else None,
        )


@dataclass
class Span:
    """Unit of speaker assignment and moaning judgment (Section 1)."""

    span_id: int
    kind: SpanKind
    display_text: str
    speaker: str = "要確認"
    gap_after: float = 0.4
    scene_break_after: bool = False
    context_before: str = ""
    context_after: str = ""
    is_moaning: bool = False
    moaning_sources: list[str] = field(default_factory=list)
    moaning_excluded_exception: bool = False
    custom_seed: int | None = None
    custom_caption: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Span:
        return cls(
            span_id=int(data["span_id"]),
            kind=data["kind"],
            display_text=str(data["display_text"]),
            speaker=str(data.get("speaker", "要確認")),
            gap_after=float(data.get("gap_after", 0.4)),
            scene_break_after=bool(data.get("scene_break_after", False)),
            context_before=str(data.get("context_before", "")),
            context_after=str(data.get("context_after", "")),
            is_moaning=bool(data.get("is_moaning", False)),
            moaning_sources=[str(x) for x in data.get("moaning_sources", [])],
            moaning_excluded_exception=bool(data.get("moaning_excluded_exception", False)),
            custom_seed=int(data["custom_seed"]) if data.get("custom_seed") is not None else None,
            custom_caption=(
                str(data["custom_caption"]) if data.get("custom_caption") is not None else None
            ),
        )


@dataclass
class Chunk:
    """Unit of Irodori-TTS synthesis (<= 80 chars, Section 1 & Section 6.1)."""

    chunk_index: int
    span_id: int
    kind: SpanKind
    speaker: str
    text: str
    gap_after: float
    display_text: str = ""
    is_moaning: bool = False

    def to_irodori_dict(self) -> dict[str, Any]:
        """Minimal Irodori payload format from Section 1."""
        return {
            "text": self.text,
            "gap_after": round(self.gap_after, 3),
            "speaker": self.speaker,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(
            chunk_index=int(data["chunk_index"]),
            span_id=int(data["span_id"]),
            kind=data.get("kind", "line"),
            speaker=str(data["speaker"]),
            text=str(data["text"]),
            gap_after=float(data.get("gap_after", 0.2)),
            display_text=str(data.get("display_text", "")),
            is_moaning=bool(data.get("is_moaning", False)),
        )


@dataclass
class ScriptJob:
    """Complete serializable novel voicing job exchanged between Antigravity agent and Colab Gradio UI."""

    project_name: str
    mode: ScriptMode = "r18_strict"
    default_speaker: str = ""
    narrator_speaker: str | None = None
    default_seed: int = DEFAULT_SEED
    truncation_factor: float = DEFAULT_TRUNCATION_FACTOR
    speakers: dict[str, SpeakerSpec] = field(default_factory=dict)
    spans: list[Span] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    caption_registry: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def resolve_chunk_condition(self, chunk: Chunk) -> tuple[str, int]:
        """Resolve effective (caption, seed) per Section 7 exact match rule."""
        speaker_reg = self.caption_registry.get(chunk.speaker, {})
        override = speaker_reg.get(chunk.text)
        if isinstance(override, dict):
            caption = str(override.get("caption", ""))
            seed = int(override.get("seed", self.default_seed))
            return caption, seed

        spec = self.speakers.get(chunk.speaker)
        if spec is not None:
            return spec.normal_caption, spec.default_seed
        return "", self.default_seed

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "project_name": self.project_name,
            "mode": self.mode,
            "default_speaker": self.default_speaker,
            "narrator_speaker": self.narrator_speaker,
            "default_seed": self.default_seed,
            "truncation_factor": self.truncation_factor,
            "speakers": {k: asdict(v) for k, v in self.speakers.items()},
            "spans": [asdict(s) for s in self.spans],
            "chunks": [asdict(c) for c in self.chunks],
            "caption_registry": self.caption_registry,
            "warnings": self.warnings,
            "stats": self.stats,
        }

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScriptJob:
        speakers = {
            str(k): SpeakerSpec.from_dict(v)
            for k, v in (data.get("speakers") or {}).items()
            if isinstance(v, dict)
        }
        spans = [Span.from_dict(s) for s in (data.get("spans") or [])]
        chunks = [Chunk.from_dict(c) for c in (data.get("chunks") or [])]
        return cls(
            project_name=str(data.get("project_name", "untitled")),
            mode=data.get("mode", "r18_strict"),
            default_speaker=str(data.get("default_speaker", "")),
            narrator_speaker=data.get("narrator_speaker"),
            default_seed=int(data.get("default_seed", DEFAULT_SEED)),
            truncation_factor=float(data.get("truncation_factor", DEFAULT_TRUNCATION_FACTOR)),
            speakers=speakers,
            spans=spans,
            chunks=chunks,
            caption_registry=dict(data.get("caption_registry") or {}),
            warnings=[str(w) for w in (data.get("warnings") or [])],
            stats=dict(data.get("stats") or {}),
        )

    @classmethod
    def load_json(cls, path: str | Path) -> ScriptJob:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

