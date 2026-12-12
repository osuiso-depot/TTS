"""Facade over Aratako/Irodori-TTS InferenceRuntime plus deterministic MockTTSEngine for local tests."""

from __future__ import annotations

import gc
import hashlib
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio_io import DEFAULT_SAMPLE_RATE, get_audio_duration, write_wav_float32
from .gpu_profile import (
    DEFAULT_CODEC_REPO,
    GPUInfo,
    RuntimeProfile,
    detect_gpu,
    resolve_profile_choice,
)


@dataclass
class SynthesizeParams:
    """Normalized synthesis parameters for one chunk or one-shot request (Irodori-TTS v5)."""

    text: str
    caption: str | None = None
    voice_caption: str | None = None
    style_caption: str | None = None
    ref_wavs: list[Path] | None = None
    ref_latent: Path | None = None
    no_ref: bool = False
    seed: int = 42
    truncation_factor: float | None = 0.85
    num_steps: int | None = None
    duration_scale: float = 1.0
    cfg_scale_text: float = 3.0
    cfg_scale_caption: float | None = None
    cfg_scale_voice: float = 3.0
    cfg_scale_style: float = 5.0
    cfg_scale_tag: float = 5.0
    cfg_scale_speaker: float = 5.0
    max_ref_seconds: float | None = 120.0

    def resolved_style_caption(self) -> str | None:
        raw = self.style_caption if self.style_caption is not None else self.caption
        return raw.strip() if (raw and raw.strip()) else None

    def resolved_voice_caption(self, *, has_ref: bool, is_meanflow: bool = False) -> str | None:
        if has_ref or is_meanflow:
            return None
        return self.voice_caption.strip() if (self.voice_caption and self.voice_caption.strip()) else None

    def resolved_cfg_scale_style(self) -> float:
        if self.cfg_scale_caption is not None and abs(float(self.cfg_scale_style) - 5.0) < 1e-6:
            return float(self.cfg_scale_caption)
        return float(self.cfg_scale_style)


@dataclass
class SynthesizeOutput:
    """Output returned by TTSEngine.synthesize."""

    wav_path: Path
    sample_rate: int
    duration_sec: float
    used_seed: int
    elapsed_sec: float
    messages: list[str] = field(default_factory=list)


class BaseTTSEngine(ABC):
    """Abstract interface implemented by IrodoriTTSEngine and MockTTSEngine."""

    gpu: GPUInfo
    profile: RuntimeProfile

    @property
    def codec_repo(self) -> str:
        return self.profile.codec_repo

    @property
    def checkpoint_id(self) -> str:
        return self.profile.hf_checkpoint

    @abstractmethod
    def load(self, log_fn: Callable[[str], None] | None = None) -> None:
        ...

    @abstractmethod
    def switch_profile(
        self,
        choice: str,
        log_fn: Callable[[str], None] | None = None,
    ) -> RuntimeProfile:
        ...

    @abstractmethod
    def encode_reference_clips(
        self,
        clip_paths: list[Path],
        output_latent_path: Path,
        *,
        max_ref_seconds: float = 120.0,
    ) -> Path:
        ...

    @abstractmethod
    def synthesize(
        self,
        params: SynthesizeParams,
        output_wav_path: Path,
        *,
        log_fn: Callable[[str], None] | None = None,
    ) -> SynthesizeOutput:
        ...

    def status_markdown(self) -> str:
        lines = [
            f"- **GPU**: {self.gpu.summary_text}",
            f"- **選択プロファイル**: {self.profile.label}",
            f"- **チェックポイント**: `{self.profile.hf_checkpoint}`",
            f"- **実行デバイス / 精度**: `{self.profile.model_device}` / `{self.profile.model_precision}`",
            f"- **判定理由**: {self.profile.reason}",
        ]
        for w in self.profile.warnings:
            lines.append(f"- ⚠️ {w}")
        return "\n".join(lines)


class IrodoriTTSEngine(BaseTTSEngine):
    """Production engine backed by Aratako/Irodori-TTS InferenceRuntime."""

    def __init__(
        self,
        *,
        profile_choice: str = "auto",
        gpu: GPUInfo | None = None,
        codec_repo: str = DEFAULT_CODEC_REPO,
    ) -> None:
        self.gpu = gpu or detect_gpu()
        resolved = resolve_profile_choice(profile_choice, self.gpu)
        if codec_repo != resolved.codec_repo:
            resolved = RuntimeProfile(
                preset_key=resolved.preset_key,
                label=resolved.label,
                hf_checkpoint=resolved.hf_checkpoint,
                codec_repo=codec_repo,
                model_device=resolved.model_device,
                model_precision=resolved.model_precision,
                codec_device=resolved.codec_device,
                codec_precision=resolved.codec_precision,
                default_steps=resolved.default_steps,
                is_meanflow=resolved.is_meanflow,
                reason=resolved.reason,
                warnings=resolved.warnings,
            )
        self.profile = resolved
        self._runtime = None

    def _unload(self) -> None:
        if self._runtime is not None:
            try:
                self._runtime.unload()
            except Exception:
                pass
            self._runtime = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def load(self, log_fn: Callable[[str], None] | None = None) -> None:
        if self._runtime is not None:
            return
        from irodori_tts.inference_runtime import (
            InferenceRuntime,
            RuntimeKey,
            download_hf_checkpoint,
        )

        if log_fn:
            log_fn(f"チェックポイント準備中: {self.profile.hf_checkpoint}")
        ckpt_path = download_hf_checkpoint(self.profile.hf_checkpoint)
        key = RuntimeKey(
            checkpoint=ckpt_path,
            model_device=self.profile.model_device,
            codec_repo=self.profile.codec_repo,
            model_precision=self.profile.model_precision,
            codec_device=self.profile.codec_device,
            codec_precision=self.profile.codec_precision,
        )
        if log_fn:
            log_fn(f"モデルロード中 ({self.profile.model_device} / {self.profile.model_precision})...")
        self._runtime = InferenceRuntime.from_key(key)
        if log_fn:
            log_fn("モデルロード完了。")

    def switch_profile(
        self,
        choice: str,
        log_fn: Callable[[str], None] | None = None,
    ) -> RuntimeProfile:
        new_profile = resolve_profile_choice(choice, self.gpu)
        if (
            self._runtime is not None
            and new_profile.hf_checkpoint == self.profile.hf_checkpoint
            and new_profile.model_precision == self.profile.model_precision
            and new_profile.model_device == self.profile.model_device
        ):
            self.profile = new_profile
            return self.profile

        self._unload()
        self.profile = new_profile
        self.load(log_fn=log_fn)
        return self.profile

    def encode_reference_clips(
        self,
        clip_paths: list[Path],
        output_latent_path: Path,
        *,
        max_ref_seconds: float = 120.0,
    ) -> Path:
        self.load()
        assert self._runtime is not None
        import torch
        from irodori_tts.audio_io import load_audio

        max_ref_latent_steps = None
        if max_ref_seconds > 0:
            max_ref_latent_steps = max(
                1,
                math.ceil(
                    max_ref_seconds
                    * float(self._runtime.codec.sample_rate)
                    / float(int(self._runtime.codec.model.hop_length))
                ),
            )

        pieces: list[torch.Tensor] = []
        with torch.inference_mode():
            for path in clip_paths:
                wav, sr = load_audio(path)
                if len(clip_paths) == 1 and max_ref_seconds > 0:
                    max_samples = max(1, int(max_ref_seconds * float(sr)))
                    if wav.shape[1] > max_samples:
                        wav = wav[:, :max_samples]
                piece = self._runtime.codec.encode_waveform(
                    wav.unsqueeze(0),
                    sample_rate=int(sr),
                    normalize_db=-16.0,
                    ensure_max=True,
                ).cpu()
                if piece.shape[1] == 0:
                    continue
                pieces.append(piece)
                if (
                    max_ref_latent_steps is not None
                    and sum(int(p.shape[1]) for p in pieces) >= max_ref_latent_steps
                ):
                    break

        if not pieces:
            raise ValueError("参照音声から有効な潜在表現を抽出できませんでした。")

        combined = torch.cat(pieces, dim=1)
        if max_ref_latent_steps is not None and combined.shape[1] > max_ref_latent_steps:
            combined = combined[:, :max_ref_latent_steps]
        latent_2d = combined.squeeze(0).to(dtype=torch.float32).contiguous()

        out_path = Path(output_latent_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(latent_2d, out_path)
        return out_path

    def synthesize(
        self,
        params: SynthesizeParams,
        output_wav_path: Path,
        *,
        log_fn: Callable[[str], None] | None = None,
    ) -> SynthesizeOutput:
        self.load(log_fn=log_fn)
        assert self._runtime is not None
        from irodori_tts.inference_runtime import SamplingRequest, save_wav

        t0 = time.perf_counter()
        use_ref_latent = str(params.ref_latent) if (not params.no_ref and params.ref_latent is not None) else None
        use_ref_wavs = (
            [str(p) for p in params.ref_wavs]
            if (not params.no_ref and use_ref_latent is None and params.ref_wavs)
            else None
        )
        has_ref = bool(use_ref_latent or use_ref_wavs)
        eff_voice_caption = params.resolved_voice_caption(
            has_ref=has_ref, is_meanflow=self.profile.is_meanflow
        )
        eff_style_caption = params.resolved_style_caption()
        eff_cfg_style = params.resolved_cfg_scale_style()

        num_steps = params.num_steps if params.num_steps is not None else self.profile.default_steps
        req = SamplingRequest(
            text=params.text,
            voice_caption=eff_voice_caption,
            style_caption=eff_style_caption,
            ref_latent=use_ref_latent,
            ref_wavs=use_ref_wavs,
            seed=int(params.seed),
            truncation_factor=None if self.profile.is_meanflow else params.truncation_factor,
            num_steps=num_steps,
            duration_scale=float(params.duration_scale),
            cfg_scale_text=float(params.cfg_scale_text),
            cfg_scale_voice=float(params.cfg_scale_voice),
            cfg_scale_style=eff_cfg_style,
            cfg_scale_tag=float(params.cfg_scale_tag),
            cfg_scale_speaker=float(params.cfg_scale_speaker),
            max_ref_seconds=params.max_ref_seconds,
        )
        result = self._runtime.synthesize(req, log_fn=log_fn)
        out_wav = save_wav(output_wav_path, result.audio, result.sample_rate)
        elapsed = time.perf_counter() - t0
        dur = get_audio_duration(out_wav)
        return SynthesizeOutput(
            wav_path=out_wav,
            sample_rate=int(result.sample_rate),
            duration_sec=dur,
            used_seed=int(result.used_seed),
            elapsed_sec=elapsed,
            messages=list(result.messages),
        )


class MockTTSEngine(BaseTTSEngine):
    """Deterministic lightweight TTS engine for offline tests and UI smoke verification."""

    def __init__(self, *, profile_choice: str = "auto", gpu: GPUInfo | None = None) -> None:
        self.gpu = gpu or GPUInfo(
            available=True,
            name="Mock NVIDIA L4",
            vram_gb=22.5,
            compute_major=8,
            compute_minor=9,
        )
        self.profile = resolve_profile_choice(profile_choice, self.gpu)
        self.loaded = False

    def load(self, log_fn: Callable[[str], None] | None = None) -> None:
        self.loaded = True
        if log_fn:
            log_fn(f"[Mock] loaded {self.profile.hf_checkpoint}")

    def switch_profile(
        self,
        choice: str,
        log_fn: Callable[[str], None] | None = None,
    ) -> RuntimeProfile:
        self.profile = resolve_profile_choice(choice, self.gpu)
        self.loaded = True
        if log_fn:
            log_fn(f"[Mock] switched to {self.profile.label}")
        return self.profile

    def encode_reference_clips(
        self,
        clip_paths: list[Path],
        output_latent_path: Path,
        *,
        max_ref_seconds: float = 120.0,
    ) -> Path:
        out_path = Path(output_latent_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(
            "|".join(str(p.name) for p in clip_paths).encode("utf-8")
        ).hexdigest()
        out_path.write_text(f"MOCK_LATENT:{digest}:{max_ref_seconds}", encoding="utf-8")
        return out_path

    def synthesize(
        self,
        params: SynthesizeParams,
        output_wav_path: Path,
        *,
        log_fn: Callable[[str], None] | None = None,
    ) -> SynthesizeOutput:
        self.load(log_fn=log_fn)
        t0 = time.perf_counter()
        has_ref = bool(not params.no_ref and (params.ref_latent or params.ref_wavs))
        eff_voice_cap = params.resolved_voice_caption(
            has_ref=has_ref, is_meanflow=self.profile.is_meanflow
        )
        eff_style_cap = params.resolved_style_caption()
        eff_cfg_style = params.resolved_cfg_scale_style()
        key_str = "|".join(
            [
                params.text,
                eff_voice_cap or "",
                eff_style_cap or "",
                str(params.ref_latent or ""),
                ",".join(str(p) for p in (params.ref_wavs or [])),
                str(params.seed),
                str(params.truncation_factor),
                f"{float(params.duration_scale):.4f}",
                str(params.num_steps or ""),
                f"{float(params.cfg_scale_text):.4f}",
                f"{float(params.cfg_scale_voice):.4f}",
                f"{eff_cfg_style:.4f}",
                f"{float(params.cfg_scale_tag):.4f}",
                f"{float(params.cfg_scale_speaker):.4f}",
                self.profile.hf_checkpoint,
            ]
        )
        h = hashlib.sha256(key_str.encode("utf-8")).digest()
        freq_base = 220.0 + (int.from_bytes(h[:2], "big") % 440)
        freq_mod = 3.0 + (h[2] % 12)
        base_dur = max(0.35, min(4.0, 0.3 + len(params.text) * 0.045))
        dur = max(0.25, min(5.5, base_dur * max(0.5, float(params.duration_scale))))
        n_samples = int(round(dur * DEFAULT_SAMPLE_RATE))
        t = np.linspace(0.0, dur, n_samples, endpoint=False, dtype=np.float32)
        envelope = np.minimum(1.0, np.minimum(t * 25.0, (dur - t) * 25.0))
        wave = 0.25 * envelope * np.sin(2.0 * np.pi * (freq_base + 15.0 * np.sin(2.0 * np.pi * freq_mod * t)) * t)
        out_wav = write_wav_float32(output_wav_path, wave, sample_rate=DEFAULT_SAMPLE_RATE)
        return SynthesizeOutput(
            wav_path=out_wav,
            sample_rate=DEFAULT_SAMPLE_RATE,
            duration_sec=dur,
            used_seed=int(params.seed),
            elapsed_sec=time.perf_counter() - t0,
            messages=[f"[Mock] synthesized {len(params.text)} chars -> {dur:.2f}s"],
        )
