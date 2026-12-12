"""Cloud GPU auto-detection and Irodori-TTS model profile selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DEFAULT_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"

ProfileChoice = Literal["auto", "quality", "fast", "quantized_int8", "quantized_fp8"]

# Legacy v4 profile keys accepted for smooth migration
LEGACY_PROFILE_ALIASES: dict[str, str] = {
    "balanced": "quality",
    "large_int8": "quantized_int8",
}


@dataclass(frozen=True)
class GPUInfo:
    """Detected accelerator hardware information."""

    available: bool
    name: str
    vram_gb: float
    compute_major: int
    compute_minor: int

    @property
    def supports_bf16(self) -> bool:
        """NVIDIA Ampere (SM 8.0) and newer natively support bfloat16."""
        return self.available and self.compute_major >= 8

    @property
    def summary_text(self) -> str:
        if not self.available:
            return "GPU未検出 (CPUフォールバック - 推論は非常に低速です)"
        bf16_label = "bf16対応" if self.supports_bf16 else "bf16非対応(fp32推奨)"
        return (
            f"{self.name} | VRAM {self.vram_gb:.1f} GB | "
            f"SM {self.compute_major}.{self.compute_minor} ({bf16_label})"
        )


@dataclass(frozen=True)
class ModelPreset:
    """Predefined Irodori-TTS v5 checkpoint configuration."""

    key: str
    label: str
    hf_checkpoint: str
    is_meanflow: bool
    default_steps: int | None
    min_vram_gb: float
    description: str
    supports_voice_design: bool = True


MODEL_PRESETS: dict[str, ModelPreset] = {
    "quality": ModelPreset(
        key="quality",
        label="標準・高品質 (v5-Small / 1.19B)",
        hf_checkpoint="Aratako/Irodori-TTS-v5-Small",
        is_meanflow=False,
        default_steps=40,
        min_vram_gb=8.0,
        description="ModernBERT-ja＋分離Voice/Styleキャプション＆タグ制御対応のv5標準モデル。v4-Largeを上回る正読率・話者類似度でT4〜H100すべてに対応。",
        supports_voice_design=True,
    ),
    "fast": ModelPreset(
        key="fast",
        label="高速 (v5-Small-MF / MeanFlow 4ステップ)",
        hf_checkpoint="Aratako/Irodori-TTS-v5-Small-MF",
        is_meanflow=True,
        default_steps=4,
        min_vram_gb=8.0,
        description="MeanFlow蒸留により4ステップで超高速生成。参照音声＋Styleキャプション＋タグ対応（Voice Design非対応）。",
        supports_voice_design=False,
    ),
    "quantized_int8": ModelPreset(
        key="quantized_int8",
        label="省VRAM (v5-Small INT8量子化)",
        hf_checkpoint="Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only",
        is_meanflow=False,
        default_steps=40,
        min_vram_gb=6.0,
        description="torchao INT8重み量子化版。VRAM消費を抑えつつv5-Smallの全制御機能を利用可能。",
        supports_voice_design=True,
    ),
    "quantized_fp8": ModelPreset(
        key="quantized_fp8",
        label="省VRAM・高速 (v5-Small FP8量子化)",
        hf_checkpoint="Aratako/Irodori-TTS-v5-Small-Quantized/float8-weight-only",
        is_meanflow=False,
        default_steps=40,
        min_vram_gb=6.0,
        description="torchao FP8重み量子化版。L4/A100/H100 (bf16対応GPU) 向けの省メモリ高速モデル。",
        supports_voice_design=True,
    ),
}


@dataclass(frozen=True)
class RuntimeProfile:
    """Resolved runtime configuration passed to Aratako/Irodori-TTS."""

    preset_key: str
    label: str
    hf_checkpoint: str
    codec_repo: str
    model_device: str
    model_precision: Literal["fp32", "bf16"]
    codec_device: str
    codec_precision: Literal["fp32", "bf16"]
    default_steps: int | None
    is_meanflow: bool
    reason: str
    warnings: tuple[str, ...] = ()


def detect_gpu() -> GPUInfo:
    """Detect NVIDIA CUDA GPU properties via PyTorch when available."""
    try:
        import torch
    except ImportError:
        return GPUInfo(
            available=False,
            name="CPU (torch未導入)",
            vram_gb=0.0,
            compute_major=0,
            compute_minor=0,
        )

    if not torch.cuda.is_available():
        return GPUInfo(
            available=False,
            name="CPU (CUDA未検出)",
            vram_gb=0.0,
            compute_major=0,
            compute_minor=0,
        )

    props = torch.cuda.get_device_properties(0)
    vram_gb = float(props.total_memory) / (1024.0**3)
    return GPUInfo(
        available=True,
        name=str(props.name),
        vram_gb=round(vram_gb, 2),
        compute_major=int(props.major),
        compute_minor=int(props.minor),
    )


def select_recommended_profile(gpu: GPUInfo) -> RuntimeProfile:
    """Automatically choose the best Irodori-TTS v5 checkpoint and precision for the GPU."""
    preset = MODEL_PRESETS["quality"]
    if not gpu.available:
        return RuntimeProfile(
            preset_key=preset.key,
            label=preset.label,
            hf_checkpoint=preset.hf_checkpoint,
            codec_repo=DEFAULT_CODEC_REPO,
            model_device="cpu",
            model_precision="fp32",
            codec_device="cpu",
            codec_precision="fp32",
            default_steps=preset.default_steps,
            is_meanflow=preset.is_meanflow,
            reason="GPUが割り当てられていないため、CPU上の Irodori-TTS-v5-Small (fp32) を選択しました。",
            warnings=(
                "Colabの「ランタイム > ランタイムのタイプを変更」から GPU (T4 / L4 / A100) を有効化してください。",
            ),
        )

    precision: Literal["fp32", "bf16"] = "bf16" if gpu.supports_bf16 else "fp32"
    if gpu.supports_bf16:
        reason = (
            f"{gpu.name} ({gpu.vram_gb:.1f}GB, bf16対応) を検出したため、"
            "Irodori-TTS-v5-Small (bf16) を自動選択しました。"
        )
    else:
        reason = (
            f"{gpu.name} ({gpu.vram_gb:.1f}GB, SM {gpu.compute_major}.{gpu.compute_minor}) を検出したため、"
            "安定動作する Irodori-TTS-v5-Small (fp32) を自動選択しました。"
        )
    return RuntimeProfile(
        preset_key=preset.key,
        label=preset.label,
        hf_checkpoint=preset.hf_checkpoint,
        codec_repo=DEFAULT_CODEC_REPO,
        model_device="cuda",
        model_precision=precision,
        codec_device="cuda",
        codec_precision="fp32",
        default_steps=preset.default_steps,
        is_meanflow=preset.is_meanflow,
        reason=reason,
    )


def resolve_profile_choice(choice: str, gpu: GPUInfo) -> RuntimeProfile:
    """Resolve explicit UI choice ('auto' | 'quality' | 'fast' | 'quantized_int8' | 'quantized_fp8')."""
    normalized = str(choice).strip().lower()
    if normalized in ("", "auto"):
        return select_recommended_profile(gpu)
    normalized = LEGACY_PROFILE_ALIASES.get(normalized, normalized)
    if normalized not in MODEL_PRESETS:
        raise ValueError(
            f"Unknown model profile '{choice}'. Expected one of: auto, {', '.join(MODEL_PRESETS)}."
        )

    preset = MODEL_PRESETS[normalized]
    warnings: list[str] = []
    if not gpu.available:
        device = "cpu"
        precision: Literal["fp32", "bf16"] = "fp32"
        warnings.append("GPU未検出のためCPU実行になります。")
    else:
        device = "cuda"
        # Irodori-TTS only accepts fp32 or bf16. Use bf16 when natively supported (SM >= 8.0),
        # otherwise fp32 (e.g. Tesla T4 SM 7.5).
        precision = "bf16" if gpu.supports_bf16 else "fp32"
        if preset.key == "quantized_fp8" and not gpu.supports_bf16:
            warnings.append(
                f"{gpu.name} は bf16/FP8 非対応世代 (SM {gpu.compute_major}.{gpu.compute_minor}) のため、"
                "FP8量子化は動作しない場合があります。T4では「標準 (v5-Small)」または「省VRAM (INT8)」を推奨します。"
            )
        elif gpu.vram_gb < preset.min_vram_gb:
            warnings.append(
                f"推奨VRAM ({preset.min_vram_gb:.0f}GB) を下回る環境 ({gpu.vram_gb:.1f}GB) です。"
            )

    return RuntimeProfile(
        preset_key=preset.key,
        label=preset.label,
        hf_checkpoint=preset.hf_checkpoint,
        codec_repo=DEFAULT_CODEC_REPO,
        model_device=device,
        model_precision=precision,
        codec_device=device,
        codec_precision="fp32",
        default_steps=preset.default_steps,
        is_meanflow=preset.is_meanflow,
        reason=f"ユーザー指定プロファイル「{preset.label}」({device}/{precision}) を適用しました。",
        warnings=tuple(warnings),
    )

