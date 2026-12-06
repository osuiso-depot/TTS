"""Audio I/O: 48kHz WAV handling, gap_after concatenation, MP3/OGG conversion, hashing, and ZIP export."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile as sf

AudioFormat = Literal["wav", "mp3", "ogg"]
DEFAULT_SAMPLE_RATE = 48000


@dataclass(frozen=True)
class ChunkAudioRecord:
    """Metadata for a generated chunk audio file."""

    chunk_index: int
    span_id: int
    speaker: str
    kind: str
    is_moaning: bool
    display_text: str
    synthesis_text: str
    effective_caption: str
    seed: int
    gap_after: float
    wav_path: Path
    duration_sec: float
    pcm_sha256: str


def read_wav_mono_float32(path: str | Path) -> tuple[np.ndarray, int]:
    """Read an audio file as 1D float32 numpy array + sample rate."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] > 1:
        mono = data.mean(axis=1)
    else:
        mono = data[:, 0]
    return np.ascontiguousarray(mono, dtype=np.float32), int(sr)


def write_wav_float32(path: str | Path, audio: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE) -> Path:
    """Write float32 PCM WAV safely (peak-clamped to [-1, 1], 16-bit PCM for max player compatibility)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    arr = np.clip(arr, -1.0, 1.0)
    sf.write(str(out), arr, int(sample_rate), subtype="PCM_16")
    return out


def get_audio_duration(path: str | Path) -> float:
    """Return audio duration in seconds."""
    info = sf.info(str(path))
    return float(info.duration)


def compute_pcm_sha256(path: str | Path) -> str:
    """Compute canonical SHA-256 over PCM16 samples + sample rate (note Section 8 content check)."""
    mono, sr = read_wav_mono_float32(path)
    pcm16 = np.clip(np.round(mono * 32767.0), -32768, 32767).astype("<i2")
    h = hashlib.sha256()
    h.update(f"sr={sr};len={len(pcm16)};".encode("ascii"))
    h.update(pcm16.tobytes())
    return h.hexdigest()


def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(audio) == 0:
        return audio
    ratio = float(dst_sr) / float(src_sr)
    dst_len = max(1, int(round(len(audio) * ratio)))
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def concat_audio_with_gaps(
    items: list[tuple[Path, float]],
    output_wav: str | Path,
    *,
    target_sr: int = DEFAULT_SAMPLE_RATE,
    trailing_silence_sec: float = 0.15,
) -> tuple[Path, float]:
    """Concatenate chunk WAVs inserting each chunk's `gap_after` silence before the next chunk."""
    if not items:
        raise ValueError("Cannot concatenate an empty list of audio items.")

    segments: list[np.ndarray] = []
    for idx, (wav_path, gap_after) in enumerate(items):
        mono, sr = read_wav_mono_float32(wav_path)
        if sr != target_sr:
            mono = _resample_linear(mono, sr, target_sr)
        segments.append(mono)
        is_last = idx == len(items) - 1
        silence_sec = trailing_silence_sec if is_last else max(0.0, float(gap_after))
        silence_samples = int(round(silence_sec * target_sr))
        if silence_samples > 0:
            segments.append(np.zeros(silence_samples, dtype=np.float32))

    merged = np.concatenate(segments, axis=0)
    out = write_wav_float32(output_wav, merged, sample_rate=target_sr)
    return out, float(len(merged)) / float(target_sr)


def convert_audio(
    wav_path: str | Path,
    fmt: AudioFormat,
    output_path: str | Path | None = None,
) -> Path:
    """Convert WAV to MP3 (320k 48kHz) or OGG (Vorbis q8 48kHz) using ffmpeg; passthrough for WAV."""
    src = Path(wav_path)
    fmt_clean = str(fmt).strip().lower()
    if fmt_clean == "wav":
        if output_path is not None and Path(output_path).resolve() != src.resolve():
            dst = Path(output_path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return dst
        return src

    if fmt_clean not in ("mp3", "ogg"):
        raise ValueError(f"Unsupported output audio format: {fmt}")

    dst = Path(output_path) if output_path is not None else src.with_suffix(f".{fmt_clean}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            f"ffmpeg が見つからないため {fmt_clean.upper()} へ変換できません。WAV 形式を選択するか ffmpeg を導入してください。"
        )

    if fmt_clean == "mp3":
        cmd = [
            ffmpeg, "-y", "-v", "error",
            "-i", str(src),
            "-ar", str(DEFAULT_SAMPLE_RATE),
            "-codec:a", "libmp3lame",
            "-b:a", "320k",
            str(dst),
        ]
    else:
        cmd = [
            ffmpeg, "-y", "-v", "error",
            "-i", str(src),
            "-ar", str(DEFAULT_SAMPLE_RATE),
            "-codec:a", "libvorbis",
            "-q:a", "8",
            str(dst),
        ]

    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed ({fmt_clean}): {res.stderr.strip()}")
    return dst


def _safe_filename_part(text: str, max_len: int = 24) -> str:
    cleaned = "".join(
        ch if (ch.isalnum() or ch in ("_", "-") or ("\u3040" <= ch <= "\u9fff")) else "_"
        for ch in text
    )
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return (cleaned[:max_len] or "item")


def package_batch_zip(
    *,
    project_name: str,
    records: list[ChunkAudioRecord],
    merged_audio_path: Path,
    output_zip_path: str | Path,
    export_format: AudioFormat = "wav",
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Create a downloadable ZIP containing merged audio, per-chunk assets, and JSON/CSV manifests."""
    zip_path = Path(output_zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_conv_dir = zip_path.parent / "_zip_conv"

    manifest_rows: list[dict[str, Any]] = []
    try:
        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            merged_ext = merged_audio_path.suffix.lstrip(".") or export_format
            zf.write(merged_audio_path, arcname=f"00_{_safe_filename_part(project_name)}_merged.{merged_ext}")

            for rec in records:
                speaker_part = _safe_filename_part(rec.speaker, max_len=16)
                tag = "moan" if rec.is_moaning else rec.kind
                if export_format == "wav":
                    src_file = rec.wav_path
                else:
                    tmp_conv_dir.mkdir(parents=True, exist_ok=True)
                    src_file = convert_audio(
                        rec.wav_path,
                        export_format,
                        tmp_conv_dir / f"{rec.chunk_index:04d}.{export_format}",
                    )
                arc_name = f"chunks/{rec.chunk_index:04d}_s{rec.span_id:04d}_{speaker_part}_{tag}.{export_format}"
                zf.write(src_file, arcname=arc_name)
                manifest_rows.append(
                    {
                        "chunk_index": rec.chunk_index,
                        "span_id": rec.span_id,
                        "speaker": rec.speaker,
                        "kind": rec.kind,
                        "is_moaning": rec.is_moaning,
                        "display_text": rec.display_text,
                        "synthesis_text": rec.synthesis_text,
                        "effective_caption": rec.effective_caption,
                        "seed": rec.seed,
                        "gap_after": rec.gap_after,
                        "duration_sec": round(rec.duration_sec, 3),
                        "pcm_sha256": rec.pcm_sha256,
                        "archive_file": arc_name,
                    }
                )

            manifest_payload = {
                "project_name": project_name,
                "export_format": export_format,
                "chunk_count": len(manifest_rows),
                "metadata": extra_metadata or {},
                "chunks": manifest_rows,
            }
            zf.writestr(
                "manifest.json",
                json.dumps(manifest_payload, ensure_ascii=False, indent=2),
            )

            csv_buf = io.StringIO()
            fieldnames = [
                "chunk_index",
                "span_id",
                "speaker",
                "kind",
                "is_moaning",
                "display_text",
                "synthesis_text",
                "effective_caption",
                "seed",
                "gap_after",
                "duration_sec",
                "pcm_sha256",
                "archive_file",
            ]
            writer = csv.DictWriter(csv_buf, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(manifest_rows)
            zf.writestr("manifest.csv", "\ufeff" + csv_buf.getvalue())
    finally:
        if tmp_conv_dir.exists():
            shutil.rmtree(tmp_conv_dir, ignore_errors=True)

    return zip_path

