#!/usr/bin/env python3
"""Build ready-to-upload Google Drive preset package (16 characters) from D:\\Dataset\\GalGame.

Includes:
  - 12 pre-curated characters from LoveCube (3), LOVELY×CATION (5), Shuffle2 (4)
  - 4 auto-curated main heroines from index.json datasets:
      * Azarashi Soft_Amakano+ : 聖, こはる, 紗雪
      * Navel_SHUFFLE! Episode 2 : きらら

Outputs 48kHz mono PCM WAV clips (matching DACVAE's native 48kHz sample rate) plus preset.json
with normal & moaning caption slots under `drive_upload/IrodoriTTS/` (gitignored).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running directly from repo root without editable install
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from irodori_studio.drive_storage import ensure_layout  # noqa: E402
from irodori_studio.preset_manager import (  # noqa: E402
    DEFAULT_MOANING_CAPTION,
    DEFAULT_NORMAL_CAPTION,
    VoicePreset,
)

DEFAULT_DATASET_ROOT = Path(r"D:\Dataset\GalGame")
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "drive_upload" / "IrodoriTTS"


@dataclass(frozen=True)
class CuratedSpec:
    preset_id: str
    folder_name: str
    file_prefix: str
    game_title: str
    speaker_name: str
    aliases: tuple[str, ...]
    normal_caption: str = DEFAULT_NORMAL_CAPTION
    moaning_caption: str = DEFAULT_MOANING_CAPTION


@dataclass(frozen=True)
class AutoCurateSpec:
    preset_id: str
    dataset_folder: str
    index_speaker_name: str
    game_title: str
    speaker_name: str
    aliases: tuple[str, ...]
    target_min_sec: float = 48.0
    target_max_sec: float = 72.0
    clip_min_sec: float = 5.5
    clip_max_sec: float = 12.5
    normal_caption: str = DEFAULT_NORMAL_CAPTION
    moaning_caption: str = DEFAULT_MOANING_CAPTION


CURATED_12: tuple[CuratedSpec, ...] = (
    # LoveCube (NEKO WORK H)
    CuratedSpec("lovecube_akira", "LoveCube", "akira", "LOVE³", "聖", ("akira", "東坊城聖")),
    CuratedSpec("lovecube_iori", "LoveCube", "iori", "LOVE³", "伊織", ("iori", "天羽伊織")),
    CuratedSpec("lovecube_nodoka", "LoveCube", "nodoka", "LOVE³", "和花", ("nodoka", "志鷹和花")),
    # LOVELY×CATION (hibiki works)
    CuratedSpec("lovelycation_aya", "LOVELY×CATION", "aya", "LOVELY×CATION", "綾", ("aya", "黒川綾")),
    CuratedSpec("lovelycation_mis", "LOVELY×CATION", "mis", "LOVELY×CATION", "三朝", ("mis", "七沢三朝")),
    CuratedSpec("lovelycation_ser", "LOVELY×CATION", "ser", "LOVELY×CATION", "瀬良", ("ser", "犬吠埼瀬良")),
    CuratedSpec("lovelycation_yuk", "LOVELY×CATION", "yuk", "LOVELY×CATION", "優希", ("yuk", "月岡優希")),
    CuratedSpec("lovelycation_yun", "LOVELY×CATION", "yun", "LOVELY×CATION", "由仁", ("yun", "天ヶ瀬由仁")),
    # Shuffle2 (Navel)
    CuratedSpec("shuffle2_kohaku", "Shuffle2", "fem_koh", "SHUFFLE!2", "琥珀", ("fem_koh", "kohaku")),
    CuratedSpec("shuffle2_limus", "Shuffle2", "fem_lms", "SHUFFLE!2", "リムス", ("fem_lms", "limus")),
    CuratedSpec("shuffle2_lisia", "Shuffle2", "fem_lth", "SHUFFLE!2", "リシア", ("fem_lth", "lisia")),
    CuratedSpec("shuffle2_neria", "Shuffle2", "fem_nel", "SHUFFLE!2", "ネリア", ("fem_nel", "neria")),
)

AUTO_CURATE_4: tuple[AutoCurateSpec, ...] = (
    AutoCurateSpec(
        "amakano_hijiri",
        "Azarashi Soft_Amakano+",
        "聖",
        "アマカノ+",
        "聖",
        ("氷見山玲", "アマカノ聖"),
    ),
    AutoCurateSpec(
        "amakano_koharu",
        "Azarashi Soft_Amakano+",
        "こはる",
        "アマカノ+",
        "こはる",
        ("高社紗雪妹", "星川こはる"),
    ),
    AutoCurateSpec(
        "amakano_sayuki",
        "Azarashi Soft_Amakano+",
        "紗雪",
        "アマカノ+",
        "紗雪",
        ("高社紗雪",),
    ),
    AutoCurateSpec(
        "shuffle2_kirara",
        "Navel_SHUFFLE! Episode 2 ~Kami ni mo Akuma ni mo Nerawareteiru Otoko~",
        "きらら",
        "SHUFFLE!2",
        "きらら",
        ("kirara", "木下きらら"),
    ),
    AutoCurateSpec(
        "shuffle2_citrine",
        "Navel_SHUFFLE! Episode 2 ~Kami ni mo Akuma ni mo Nerawareteiru Otoko~",
        "シトリン",
        "SHUFFLE!2",
        "シトリン",
        ("citrine", "妹・後輩"),
        normal_caption="若い女性の声。少しさっぱりした元気な後輩・妹トーンで、親しみやすくテンポよく話す。",
        moaning_caption="若い女性の声。後輩・妹らしい少し背伸びした可愛らしい響きで、息を乱して熱っぽく喘ぐように話す。",
    ),
)

_NOISY_TEXT_RE = re.compile(r"[♡♥♪★☆ぁ-ぉ]{3,}|[！!]{2,}|[？?]{2,}|…{3,}|[っッ][！!]|んっ|はぁ|あっ")


def probe_duration(path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe が見つかりません。PATH を確認してください。")
    res = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(res.stdout.strip())


def convert_to_48k_mono_wav(src: Path, dst: Path) -> float:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg が見つかりません。PATH を確認してください。")
    dst.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {src}: {res.stderr.strip()}")
    return probe_duration(dst)


def score_transcript_for_clean_reference(text: str) -> float | None:
    """Score a transcript for clean reference-voice suitability; return None to reject."""
    clean = text.strip()
    if not (20 <= len(clean) <= 72):
        return None
    if _NOISY_TEXT_RE.search(clean):
        return None
    if clean.count("！") > 1 or clean.count("!") > 1:
        return None
    if clean.startswith(("「", "（", "…", "っ")):
        return None

    score = 0.0
    # Ideal mid-length conversational line
    score += 20.0 - abs(len(clean) - 42) * 0.4
    if clean.endswith("。"):
        score += 8.0
    if "、" in clean:
        score += 4.0
    if "？" not in clean and "！" not in clean:
        score += 5.0
    if "…" in clean:
        score -= 4.0
    return score


def select_clean_clips_from_index(
    dataset_dir: Path,
    spec: AutoCurateSpec,
    max_probe_candidates: int = 60,
) -> list[tuple[Path, str, float]]:
    """Auto-select clean 5.5-12.5s dialogue clips totaling ~48-72s from index.json."""
    index_path = dataset_dir / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"index.json not found in {dataset_dir}")

    entries: list[dict[str, Any]] = json.loads(index_path.read_text(encoding="utf-8"))
    scored: list[tuple[float, Path, str]] = []

    for item in entries:
        if str(item.get("Speaker", "")).strip() != spec.index_speaker_name:
            continue
        rel = item.get("FilePath")
        if not rel:
            continue
        audio_path = dataset_dir / str(rel).replace("\\", "/")
        if not audio_path.is_file():
            continue
        txt = str(item.get("Text", "")).strip()
        sc = score_transcript_for_clean_reference(txt)
        if sc is None:
            continue
        scored.append((sc, audio_path, txt))

    if not scored:
        raise RuntimeError(
            f"No clean candidate clips found for speaker '{spec.index_speaker_name}' in {dataset_dir}"
        )

    # Sort by score desc and spread across the top candidates
    scored.sort(key=lambda x: (-x[0], x[1].name))
    top_pool = scored[: max_probe_candidates * 3]
    step = max(1, len(top_pool) // max_probe_candidates)
    probe_list = top_pool[::step][:max_probe_candidates]

    selected: list[tuple[Path, str, float]] = []
    total_sec = 0.0

    for _, apath, txt in probe_list:
        try:
            dur = probe_duration(apath)
        except Exception:
            continue
        if not (spec.clip_min_sec <= dur <= spec.clip_max_sec):
            continue
        if total_sec + dur > spec.target_max_sec and total_sec >= spec.target_min_sec:
            continue
        selected.append((apath, txt, dur))
        total_sec += dur
        if total_sec >= spec.target_min_sec and len(selected) >= 5:
            break

    # Fallback: relax clip duration bounds slightly if below target_min_sec
    if total_sec < 30.0:
        seen = {p for p, _, _ in selected}
        for _, apath, txt in probe_list:
            if apath in seen:
                continue
            try:
                dur = probe_duration(apath)
            except Exception:
                continue
            if 3.0 <= dur <= 15.0:
                selected.append((apath, txt, dur))
                total_sec += dur
                seen.add(apath)
                if total_sec >= 40.0:
                    break

    return selected


def build_presets(
    *,
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> list[VoicePreset]:
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    layout = ensure_layout(output_root, template_dir=REPO_ROOT / "config_templates")
    built: list[VoicePreset] = []

    print(f"=== Building 16 GalGame Presets -> {layout.presets} ===")

    # 1. Process 12 pre-curated characters
    for spec in CURATED_12:
        src_dir = dataset_root / spec.folder_name
        if not src_dir.is_dir():
            print(f"[SKIP] Missing folder: {src_dir}")
            continue
        matched_files = sorted(
            p
            for p in src_dir.iterdir()
            if p.is_file() and re.match(rf"^{re.escape(spec.file_prefix)}_\d+$", p.stem)
        )
        if not matched_files:
            print(f"[SKIP] No clips matched prefix '{spec.file_prefix}' in {src_dir}")
            continue

        pdir = layout.presets / spec.preset_id
        clips_dir = pdir / "clips"
        if clips_dir.exists():
            shutil.rmtree(clips_dir)
        clips_dir.mkdir(parents=True, exist_ok=True)

        rel_clips: list[str] = []
        total_sec = 0.0
        for idx, src_audio in enumerate(matched_files, start=1):
            dst_name = f"{idx:02d}_{src_audio.stem}.wav"
            dur = convert_to_48k_mono_wav(src_audio, clips_dir / dst_name)
            rel_clips.append(f"clips/{dst_name}")
            total_sec += dur

        preset = VoicePreset(
            preset_id=spec.preset_id,
            display_name=f"[{spec.game_title}] {spec.speaker_name}",
            game_title=spec.game_title,
            speaker_name=spec.speaker_name,
            clips=rel_clips,
            total_duration_sec=round(total_sec, 1),
            normal_caption=spec.normal_caption,
            moaning_caption=spec.moaning_caption,
            default_seed=42,
            source_type="galgame_curated",
            notes=f"Curated from {spec.folder_name} ({spec.file_prefix}_*)",
            aliases=list(spec.aliases),
        )
        (pdir / "preset.json").write_text(
            json.dumps(preset.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        built.append(preset)
        print(
            f"  [CURATED] {preset.display_name:<22} | {len(rel_clips):2d} clips | {total_sec:5.1f}s -> {spec.preset_id}"
        )

    # 2. Process auto-curated characters (4 main heroines + Citrine)
    for spec in AUTO_CURATE_4:
        src_dir = dataset_root / spec.dataset_folder
        if not src_dir.is_dir():
            print(f"[SKIP] Missing dataset folder: {src_dir}")
            continue

        chosen = select_clean_clips_from_index(src_dir, spec)
        pdir = layout.presets / spec.preset_id
        clips_dir = pdir / "clips"
        if clips_dir.exists():
            shutil.rmtree(clips_dir)
        clips_dir.mkdir(parents=True, exist_ok=True)

        rel_clips = []
        transcripts: list[str] = []
        total_sec = 0.0
        for idx, (src_audio, txt, _) in enumerate(chosen, start=1):
            dst_name = f"{idx:02d}_{src_audio.stem}.wav"
            dur = convert_to_48k_mono_wav(src_audio, clips_dir / dst_name)
            rel_clips.append(f"clips/{dst_name}")
            transcripts.append(f"{dst_name}: {txt}")
            total_sec += dur

        preset = VoicePreset(
            preset_id=spec.preset_id,
            display_name=f"[{spec.game_title}] {spec.speaker_name}",
            game_title=spec.game_title,
            speaker_name=spec.speaker_name,
            clips=rel_clips,
            total_duration_sec=round(total_sec, 1),
            normal_caption=spec.normal_caption,
            moaning_caption=spec.moaning_caption,
            default_seed=42,
            source_type="galgame_auto_curated",
            notes="Auto-curated clean dialogue clips:\n" + "\n".join(transcripts),
            aliases=list(spec.aliases),
        )
        (pdir / "preset.json").write_text(
            json.dumps(preset.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        built.append(preset)
        print(
            f"  [AUTO   ] {preset.display_name:<22} | {len(rel_clips):2d} clips | {total_sec:5.1f}s -> {spec.preset_id}"
        )

    # Write a convenient summary index at Drive root
    summary_path = layout.presets / "presets_index.json"
    summary_path.write_text(
        json.dumps([p.to_dict() for p in built], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nDone! Built {len(built)} presets under {layout.root}")
    return built


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build 16 GalGame voice presets for Google Drive.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args(argv)
    build_presets(dataset_root=args.dataset_root, output_root=args.output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

