#!/usr/bin/env python3
"""Build adopted Hugging Face visual-novel voice presets into drive_upload/IrodoriTTS/presets/.

Uses HTTP Range reads over Parquet shards from `joujiboi/Galgame-VisualNovel-Reupload`
so only the selected clean dialogue clips (~50-70s per character) are downloaded and converted
to 48kHz mono 16-bit PCM WAV (matching Irodori-TTS DACVAE's native sample rate).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import requests
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from irodori_studio.drive_storage import ensure_layout  # noqa: E402
from irodori_studio.preset_manager import PresetManager, VoicePreset  # noqa: E402

HF_BASE_URL = "https://huggingface.co/datasets/joujiboi/Galgame-VisualNovel-Reupload/resolve/main"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "drive_upload" / "IrodoriTTS"


@dataclass(frozen=True)
class HFPresetSpec:
    preset_id: str
    game_title: str
    speaker_name: str
    hf_parquet_paths: tuple[str, ...]
    audio_id_regex: str
    aliases: tuple[str, ...]
    normal_caption: str
    moaning_caption: str
    target_min_sec: float = 50.0
    target_max_sec: float = 72.0
    clip_min_sec: float = 4.5
    clip_max_sec: float = 13.0
    explicit_audio_ids: tuple[str, ...] | None = None


ADOPTED_HF_SPECS: tuple[HFPresetSpec, ...] = (
    HFPresetSpec(
        preset_id="liptrip_chz",
        game_title="LipTrip",
        speaker_name="千鶴",
        hf_parquet_paths=(
            "SukeraSomero_LipTrip_My_Boss_Is_My_Heat_Suppressant/train-00000-of-00001.parquet",
        ),
        audio_id_regex=r"^chz_",
        aliases=("千鶴上司", "chz", "女性上司"),
        normal_caption="成熟した大人の女性の声。低めで落ち着いた優しいトーンで、余裕のある上司らしく丁寧に話す。",
        moaning_caption="成熟した大人の女性の声。低めで熱っぽく潤んだ響きに掠れた息づかいを混ぜ、抑えきれない快感に声を震わせながら喘ぐように話す。",
    ),
    HFPresetSpec(
        preset_id="grisaia_asako",
        game_title="グリザイア",
        speaker_name="日下部麻子",
        hf_parquet_paths=(
            "Frontwing_Grisaia_no_Meikyuu_LE_LABYRINTHE_DE_LA_GRISAIA/train-00002-of-00003.parquet",
        ),
        audio_id_regex=r"^asa_",
        aliases=("麻子", "あさこ", "asako"),
        normal_caption="成熟した大人の女性の声。低めで少しハスキーな響きを持ち、豪快でサバサバした頼れるお姉さん口調で話す。",
        moaning_caption="成熟した大人の女性の声。低めでハスキーな掠れた息づかいを漏らし、普段の余裕を崩して快感に声を震わせながら喘ぐように話す。",
    ),
    HFPresetSpec(
        preset_id="grisaia_pt_tohka",
        game_title="グリザイアPT",
        speaker_name="獅子ヶ谷桐花",
        hf_parquet_paths=(
            "Frontwing_Grisaia_Phantom_Trigger_Vol_2/train-00000-of-00001.parquet",
            "Frontwing_Grisaia_Phantom_Trigger_Vol_1/train-00000-of-00001.parquet",
        ),
        audio_id_regex=r"^TOK_",
        aliases=("桐花", "トーカ", "tohka"),
        normal_caption="若い女性の声。芯があり張りの強い凛々しいトーンで、少し強気でハキハキと話す。",
        moaning_caption="若い女性の声。普段の強気で張りのあるトーンが熱っぽく乱れ、息を弾ませながら悔しげに快感へ震えて喘ぐように話す。",
    ),
    HFPresetSpec(
        preset_id="mangekyou_kirie",
        game_title="美少女万華鏡",
        speaker_name="篝ノ霧枝",
        hf_parquet_paths=(
            "ωstar_Bishoujo_Mangekyou_Norowareshi_Densetsu_no_Shoujo/train-00000-of-00001.parquet",
        ),
        audio_id_regex=r"^\d+_kiri\d",
        aliases=("霧枝", "きりえ", "kirie"),
        normal_caption="妖艶でミステリアスな女性の声。落ち着いた艶のある響きで、余裕と気品を漂わせながら魅惑的に話す。",
        moaning_caption="妖艶でミステリアスな女性の声。艶っぽく潤んだ熱い吐息を絡め、快感にとろけるように甘く深く喘ぎながら話す。",
    ),
    HFPresetSpec(
        preset_id="henpri_taeka",
        game_title="ヘンタイ・プリズン",
        speaker_name="波多江妙花",
        hf_parquet_paths=(
            "Qruppo_Hentai_Prison/train-00000-of-00009.parquet",
            "Qruppo_Hentai_Prison/train-00001-of-00009.parquet",
        ),
        audio_id_regex=r"^taeka\d",
        aliases=("妙花", "たえか", "taeka", "組長"),
        normal_caption="成熟した大人の女性の声。非常に低く落ち着いた渋みのある響きで、貫禄と余裕を漂わせた姐御口調で話す。",
        moaning_caption="成熟した大人の女性の声。低く渋みのある声が熱っぽく潤み、掠れた息づかいを漏らしながら抑えきれない快感に震えて喘ぐように話す。",
    ),
    HFPresetSpec(
        preset_id="unison_tsubaki",
        game_title="時計仕掛けのレイライン",
        speaker_name="壬生鍔姫",
        hf_parquet_paths=(
            "Unison_Shift_Blossom_Tokeijikake_no_Ley_Line_Tasogaredoki_no_Kyoukaisen/train-00000-of-00002.parquet",
            "Unison_Shift_Blossom_Tokeijikake_no_Ley_Line_Tasogaredoki_no_Kyoukaisen/train-00001-of-00002.parquet",
        ),
        audio_id_regex=r"^VO_TSUBAKI",
        aliases=("鍔姫", "椿", "つばき", "tsubaki", "風紀委員"),
        normal_caption="凛々しく知的な女性の声。低めで芯の通った落ち着いたトーンで、規律正しく頼もしいリーダーらしく明快に話す。",
        moaning_caption="凛々しく知的な女性の声。普段の低めで引き締まったトーンが熱っぽく乱れ、必死に堪えようとしながらも甘い吐息を漏らして喘ぐように話す。",
    ),
    HFPresetSpec(
        preset_id="cabbage_lim",
        game_title="さくらの雲＊スカアレットの恋",
        speaker_name="リーメイ",
        hf_parquet_paths=(
            "Cabbage_Soft_Sakura_no_Kumo_Scarlet_no_Koi/train-00000-of-00003.parquet",
            "Cabbage_Soft_Sakura_no_Kumo_Scarlet_no_Koi/train-00001-of-00003.parquet",
        ),
        audio_id_regex=r"^lim_",
        aliases=("李梅", "リミ", "lim", "リーメイ"),
        normal_caption="男前で粋な大人の女性の声。低めで張りのある落ち着いた響きで、気っぷが良く余裕を漂わせたボーイッシュな姐御口調で話す。",
        moaning_caption="男前で粋な大人の女性の声。普段の低めで余裕ある響きが熱っぽく潤み、掠れた息を漏らしながら快感に声を震わせて喘ぐように話す。",
    ),
    HFPresetSpec(
        preset_id="cube_amn",
        game_title="サメと生きる七日間",
        speaker_name="天竺天音",
        hf_parquet_paths=(
            "CUBE_Same_to_Ikiru_Nanokakan/train-00000-of-00002.parquet",
            "CUBE_Same_to_Ikiru_Nanokakan/train-00001-of-00002.parquet",
        ),
        audio_id_regex=r"^AMN\d",
        aliases=("天音", "あまね", "amane", "amn"),
        normal_caption="気だるく落ち着いた女性の声。やや低めで少しハスキーなアンニュイな響きを持ち、力を抜いたダウナーで色気のあるトーンで話す。",
        moaning_caption="気だるく落ち着いた女性の声。少しハスキーで脱力した声が熱っぽくとろけ、艶のある吐息を絡めながら甘く気だるげに喘ぐように話す。",
    ),
    HFPresetSpec(
        preset_id="waffle_sil",
        game_title="毒舌悪魔とムッツリ天使",
        speaker_name="シルフィア",
        hf_parquet_paths=(
            "Waffle_Dokuzetsu_Akuma_to_Muttsuri_Tenshi_to_no_Yojouhan_Kurashi/train-00000-of-00001.parquet",
        ),
        audio_id_regex=r"^sil\d",
        aliases=("シル", "シルフィア", "sil", "毒舌上司"),
        normal_caption="クールで鋭い女性の声。滑舌が良く冷ややかな響きで、丁寧な敬語のまま容赦なく刺すような毒舌トーンで話す。",
        moaning_caption="クールで鋭い女性の声。普段の冷徹で整った敬語トーンが熱っぽく崩れ、悔しげに息を乱しながら快感に震えて喘ぐように話す。",
    ),
    HFPresetSpec(
        preset_id="minori_fuk",
        game_title="罪ノ光ランデヴー",
        speaker_name="椿風香",
        hf_parquet_paths=(
            "minori_Tsumi_no_Hikari_Rendezvous/train-00000-of-00002.parquet",
            "minori_Tsumi_no_Hikari_Rendezvous/train-00001-of-00002.parquet",
        ),
        audio_id_regex=r"^fuk-",
        aliases=("風香", "ふうか", "fuka", "fuk"),
        normal_caption="上品で落ち着いた大人の女性の声。澄んだ中低音のアルトで、穏やかな優しさと包容力を漂わせながら丁寧に話す。",
        moaning_caption="上品で落ち着いた大人の女性の声。澄んだ穏やかな声が熱っぽく潤み、繊細な吐息を漏らしながら甘く切なく喘ぐように話す。",
    ),
    HFPresetSpec(
        preset_id="whirlpool_yuki",
        game_title="G.I.B.",
        speaker_name="黒河有佳乃",
        hf_parquet_paths=(
            "Whirlpool_G_I_B_Girls_in_Black/train-00000-of-00002.parquet",
            "Whirlpool_G_I_B_Girls_in_Black/train-00001-of-00002.parquet",
        ),
        audio_id_regex=r"^yuk_",
        aliases=("有佳乃", "ゆかの", "ユキ", "yuki", "yuk"),
        normal_caption="冷静で頼もしい女性の声。クリアで聴き取りやすい中音域で、真面目で知的な先輩エージェントのようにテキパキと話す。",
        moaning_caption="冷静で頼もしい女性の声。普段の真面目で落ち着いたトーンが熱っぽく乱れ、恥ずかしそうに息を弾ませながら甘く喘ぐように話す。",
    ),
    HFPresetSpec(
        preset_id="lump_fin",
        game_title="アルカナ・アルケミア",
        speaker_name="フィーネ（お姉さん）",
        hf_parquet_paths=(
            "Lump_of_Sugar_Arcana_Alchemia/train-00000-of-00004.parquet",
            "Lump_of_Sugar_Arcana_Alchemia/train-00001-of-00004.parquet",
        ),
        audio_id_regex=r"^fin_",
        # Explicitly curated adult/older-sister mode (フィネシア) clips only — excludes childlike third-person フィーネ clips
        explicit_audio_ids=(
            "fin_000006",
            "fin_000009",
            "fin_001598",
            "fin_001599",
            "fin_001601",
            "fin_001603",
            "fin_001604",
            "fin_001605",
        ),
        aliases=("フィーネ", "フィネシア", "フィーネ姉", "fin"),
        normal_caption="神秘的で穏やかなお姉さんの声。柔らかく透き通る優しいアルトで、包み込むようにゆったりと囁くように話す。",
        moaning_caption="神秘的で穏やかなお姉さんの声。柔らかく透き通る吐息が熱っぽく濡れ、優しく甘く蕩けるように繊細に喘ぎながら話す。",
    ),
)

_NOISY_TEXT_RE = re.compile(
    r"[♡♥▼♪★☆ぁ-ぉ]{3,}|[！!]{2,}|[？?]{2,}|…{3,}|[っッ][！!]|んっ|はぁ|あっ|ぢゅ|じゅぷ|れろ|5\]¶"
)


class HttpRangeFile(io.RawIOBase):
    """Seekable HTTP Range file adapter for streaming remote Parquet row groups."""

    def __init__(self, url: str, session: requests.Session) -> None:
        self.session = session
        head = self.session.head(url, allow_redirects=True, timeout=25)
        head.raise_for_status()
        self.final_url = head.url
        self.size = int(head.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b: bytearray | memoryview) -> int:
        n = len(b)
        if self.pos >= self.size or n == 0:
            return 0
        end = min(self.size - 1, self.pos + n - 1)
        resp = self.session.get(
            self.final_url,
            headers={"Range": f"bytes={self.pos}-{end}"},
            timeout=45,
        )
        resp.raise_for_status()
        data = resp.content
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def score_clean_text(text: str) -> float | None:
    clean = (text or "").strip()
    if not (22 <= len(clean) <= 78):
        return None
    if _NOISY_TEXT_RE.search(clean):
        return None
    if clean.startswith(("「", "（", "…", "っ")):
        return None
    score = 22.0 - abs(len(clean) - 46) * 0.35
    if clean.endswith("。"):
        score += 7.0
    if "、" in clean:
        score += 4.0
    if "！" not in clean and "!" not in clean:
        score += 5.0
    if "…" in clean:
        score -= 3.0
    return score


def decode_to_48k_mono_wav(raw_bytes: bytes, dst: Path) -> float:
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
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        input=raw_bytes,
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr.decode("utf-8", errors="ignore"))
    return float(sf.info(str(dst)).duration)


def build_single_hf_preset(spec: HFPresetSpec, presets_dir: Path, session: requests.Session) -> VoicePreset:
    pattern = re.compile(spec.audio_id_regex)
    # Candidate tuple: (score, shard_rel, rg_idx, row_idx, base_id, text)
    candidates: list[tuple[float, str, int, int, str, str]] = []
    pf_cache: dict[str, pq.ParquetFile] = {}

    for shard_rel in spec.hf_parquet_paths:
        url = f"{HF_BASE_URL}/{shard_rel}"
        rf = HttpRangeFile(url, session)
        pf = pq.ParquetFile(rf)
        pf_cache[shard_rel] = pf
        nrg = pf.num_row_groups
        if spec.explicit_audio_ids is not None:
            wanted = {aid: idx for idx, aid in enumerate(spec.explicit_audio_ids)}
            found_ids = {c[4] for c in candidates}
            for rgi in range(nrg):
                if len(found_ids) >= len(wanted):
                    break
                tbl = pf.read_row_group(rgi, columns=["audio_ID", "text"])
                for row_idx, (aid, txt) in enumerate(
                    zip(tbl["audio_ID"].to_pylist(), tbl["text"].to_pylist(), strict=True)
                ):
                    base = str(aid).split("__")[0]
                    if base in wanted and base not in found_ids:
                        # Higher score preserves explicit_audio_ids ordering
                        sc = 1000.0 - float(wanted[base])
                        candidates.append((sc, shard_rel, rgi, row_idx, base, str(txt or "").strip()))
                        found_ids.add(base)
            if len(found_ids) >= len(wanted):
                break
            continue

        # Sample up to 28 evenly spaced row groups to gather rich variety cleanly
        n_sample = min(28, nrg)
        rgs = sorted({int(i * (nrg - 1) / max(1, n_sample - 1)) for i in range(n_sample)})
        for rgi in rgs:
            tbl = pf.read_row_group(rgi, columns=["audio_ID", "text"])
            for row_idx, (aid, txt) in enumerate(
                zip(tbl["audio_ID"].to_pylist(), tbl["text"].to_pylist(), strict=True)
            ):
                base = str(aid).split("__")[0]
                if not pattern.search(base):
                    continue
                sc = score_clean_text(str(txt or ""))
                if sc is not None:
                    candidates.append((sc, shard_rel, rgi, row_idx, base, str(txt).strip()))
            if len(candidates) >= 60:
                break
        if len(candidates) >= 40:
            break

    if not candidates:
        raise RuntimeError(f"No clean dialogue candidates found for {spec.preset_id}")

    candidates.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
    if spec.explicit_audio_ids is not None:
        probe_pool = list(candidates)
    else:
        # Pick diverse pool of up to 16 candidate rows (max 2 per row group) to probe durations
        probe_pool = []
        rg_counts: dict[tuple[str, int], int] = {}
        for c in candidates:
            key = (c[1], c[2])
            if rg_counts.get(key, 0) < 2:
                probe_pool.append(c)
                rg_counts[key] = rg_counts.get(key, 0) + 1
                if len(probe_pool) >= 16:
                    break
        if len(probe_pool) < 12:
            seen = {(c[1], c[2], c[3]) for c in probe_pool}
            for c in candidates:
                if (c[1], c[2], c[3]) not in seen:
                    probe_pool.append(c)
                    if len(probe_pool) >= 16:
                        break

    # Fetch only needed row groups' audio column
    rg_audio: dict[tuple[str, int], list] = {}
    for _, shard_rel, rgi, _, _, _ in probe_pool:
        key = (shard_rel, rgi)
        if key not in rg_audio:
            rg_audio[key] = pf_cache[shard_rel].read_row_group(rgi, columns=["audio"])["audio"].to_pylist()

    pdir = presets_dir / spec.preset_id
    clips_dir = pdir / "clips"
    if clips_dir.exists():
        shutil.rmtree(clips_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale latent cache so Colab recomputes for the new clips
    for stale in ("latent.pt", "latent.meta.json"):
        sp = pdir / stale
        if sp.is_file():
            sp.unlink()

    rel_clips: list[str] = []
    transcripts: list[str] = []
    total_sec = 0.0
    clip_num = 0

    for _, shard_rel, rgi, row_idx, base, txt in probe_pool:
        audio_obj = rg_audio[(shard_rel, rgi)][row_idx]
        raw_bytes = audio_obj.get("bytes") if isinstance(audio_obj, dict) else None
        if not raw_bytes:
            continue
        safe_base = re.sub(r"[^A-Za-z0-9_-]+", "_", base)[:32]
        tmp_wav = clips_dir / f"_probe_{safe_base}.wav"
        try:
            dur = decode_to_48k_mono_wav(raw_bytes, tmp_wav)
        except Exception:
            if tmp_wav.exists():
                tmp_wav.unlink()
            continue

        if not (spec.clip_min_sec <= dur <= spec.clip_max_sec):
            tmp_wav.unlink()
            continue
        if total_sec + dur > spec.target_max_sec and total_sec >= spec.target_min_sec:
            tmp_wav.unlink()
            continue

        clip_num += 1
        final_name = f"{clip_num:02d}_{safe_base}.wav"
        tmp_wav.rename(clips_dir / final_name)
        rel_clips.append(f"clips/{final_name}")
        transcripts.append(f"{final_name} ({dur:.1f}s): {txt}")
        total_sec += dur
        if total_sec >= spec.target_min_sec and clip_num >= 6:
            break

    if not rel_clips:
        raise RuntimeError(f"Failed to curate any valid clips for {spec.preset_id}")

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
        source_type="hf_galgame_curated",
        notes=(
            f"Source: joujiboi/Galgame-VisualNovel-Reupload ({spec.hf_parquet_paths[0]})\n"
            + "\n".join(transcripts)
        ),
        aliases=list(spec.aliases),
    )
    (pdir / "preset.json").write_text(
        json.dumps(preset.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return preset


def build_adopted_hf_presets(
    *,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    only_ids: set[str] | None = None,
) -> list[VoicePreset]:
    layout = ensure_layout(output_root, template_dir=REPO_ROOT / "config_templates")
    session = requests.Session()
    built: list[VoicePreset] = []

    print(f"=== Building Adopted HF Voice Presets -> {layout.presets} ===", flush=True)
    for spec in ADOPTED_HF_SPECS:
        if only_ids and spec.preset_id not in only_ids:
            continue
        preset = build_single_hf_preset(spec, layout.presets, session)
        built.append(preset)
        print(
            f"  [HF    ] {preset.display_name:<24} | {len(preset.clips):2d} clips | "
            f"{preset.total_duration_sec:5.1f}s -> {preset.preset_id}",
            flush=True,
        )

    # Refresh unified presets_index.json across ALL presets in layout.presets
    pm = PresetManager(layout.presets)
    all_presets = pm.list_presets()
    (layout.presets / "presets_index.json").write_text(
        json.dumps([p.to_dict() for p in all_presets], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nDone! Added/updated {len(built)} HF presets. Total presets: {len(all_presets)}", flush=True)
    return built


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build adopted HF voice presets into Drive staging folder.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of preset_ids to build.")
    args = parser.parse_args(argv)
    build_adopted_hf_presets(
        output_root=args.output_root,
        only_ids=set(args.only) if args.only else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
