"""Low-cognitive-load Gradio Studio UI for Irodori-TTS on Google Colab."""

from __future__ import annotations

import argparse
import inspect
import os
import secrets
from pathlib import Path
from typing import Any

import gradio as gr
import yaml

from ..audio_io import AudioFormat, ChunkAudioRecord
from ..batch_runner import run_oneshot, run_script_batch, verify_batch_contents
from ..drive_storage import (
    DEFAULT_DRIVE_ROOT,
    DriveLayout,
    UserDictionaries,
    configure_environment_caches,
    ensure_layout,
    load_user_dictionaries,
    save_user_dictionaries,
)
from ..gpu_profile import MODEL_PRESETS
from ..preset_manager import PresetManager
from ..script_spec.extractor import extract_novel_to_job
from ..script_spec.moaning_rules import apply_moaning_rules
from ..script_spec.schema import ScriptJob, SpeakerSpec
from ..script_spec.verifier import run_structural_verification
from ..tts_engine import BaseTTSEngine, IrodoriTTSEngine, MockTTSEngine

QUICK_EMOJIS: list[tuple[str, str]] = [
    ("🥵", "喘ぎ・熱っぽさ"),
    ("👅", "舐める音・湿り気"),
    ("💋", "リップノイズ"),
    ("👂", "耳元・囁き"),
    ("😮‍💨", "吐息・脱力"),
    ("🤭", "くすくす笑い"),
    ("🌬️", "息切れ・荒い息"),
    ("🥺", "震え声"),
    ("🫣", "照れ・恥ずかしげ"),
    ("😭", "泣き声・嗚咽"),
    ("🫶", "優しく"),
    ("⏸️", "間・沈黙"),
]

CUSTOM_CSS = """
.studio-header {
    padding: 12px 16px;
    border-radius: 10px;
    background: linear-gradient(135deg, rgba(99,102,241,0.10), rgba(236,72,153,0.08));
    border: 1px solid rgba(148,163,184,0.28);
    margin-bottom: 8px;
}
.emoji-btn {
    min-width: 46px !important;
    padding: 4px 8px !important;
}
"""


def _template_dir_default() -> Path:
    return Path(__file__).resolve().parents[3] / "config_templates"


def _speakers_from_presets(pm: PresetManager) -> dict[str, SpeakerSpec]:
    specs: dict[str, SpeakerSpec] = {}
    for p in pm.list_presets():
        specs[p.display_name] = SpeakerSpec(
            name=p.display_name,
            preset_id=p.preset_id,
            normal_caption=p.normal_caption,
            moaning_caption=p.moaning_caption,
            default_seed=p.default_seed,
        )
    return specs


def _job_to_table_rows(job: ScriptJob) -> list[list[Any]]:
    chunks_by_span: dict[int, list[str]] = {}
    for ch in job.chunks:
        chunks_by_span.setdefault(ch.span_id, []).append(ch.text)

    rows: list[list[Any]] = []
    for sp in job.spans:
        preview = " / ".join(chunks_by_span.get(sp.span_id, []))
        rows.append(
            [
                sp.span_id,
                sp.kind,
                sp.speaker,
                bool(sp.is_moaning),
                sp.display_text,
                preview,
                round(sp.gap_after, 2),
                sp.custom_seed if sp.custom_seed is not None else "",
            ]
        )
    return rows


def _sync_table_into_job(
    job: ScriptJob,
    table_data: Any,
    dicts: UserDictionaries,
    preset_manager: PresetManager,
) -> tuple[ScriptJob, str]:
    """Apply edits from the Gradio Dataframe back into ScriptJob and recompute rules."""
    if table_data is None:
        return job, "台本データがありません。"

    if hasattr(table_data, "values"):
        rows = table_data.values.tolist()
    else:
        rows = list(table_data)

    span_map = {s.span_id: s for s in job.spans}
    cond1_ids: list[int] = []
    exception_ids: list[int] = []

    for row in rows:
        if not row or len(row) < 4:
            continue
        try:
            sid = int(row[0])
        except (TypeError, ValueError):
            continue
        sp = span_map.get(sid)
        if sp is None:
            continue

        speaker_val = str(row[2]).strip() or job.default_speaker or "要確認"
        sp.speaker = speaker_val

        # Register speaker metadata if matched to a preset
        if speaker_val not in job.speakers and speaker_val not in ("SKIP", "要確認"):
            preset = preset_manager.resolve_speaker(speaker_val)
            if preset is not None:
                job.speakers[speaker_val] = SpeakerSpec(
                    name=speaker_val,
                    preset_id=preset.preset_id,
                    normal_caption=preset.normal_caption,
                    moaning_caption=preset.moaning_caption,
                    default_seed=preset.default_seed,
                )

        moan_flag = row[3] in (True, "True", "true", "1", 1)
        if moan_flag:
            cond1_ids.append(sid)
        else:
            # Explicit uncheck in UI acts as Section 5.3 exception if lexicon matches
            exception_ids.append(sid)

        if len(row) >= 7 and row[6] not in (None, ""):
            try:
                sp.gap_after = max(0.0, min(5.0, float(row[6])))
            except (TypeError, ValueError):
                pass
        if len(row) >= 8:
            raw_seed = str(row[7]).strip()
            if raw_seed:
                try:
                    sp.custom_seed = int(float(raw_seed))
                except (TypeError, ValueError):
                    pass
            else:
                sp.custom_seed = None

    report = apply_moaning_rules(
        job,
        cond1_span_ids=cond1_ids,
        moaning_lexicon=dicts.moaning_lexicon,
        exception_span_ids=exception_ids,
        replacement_table=dicts.replacement_table,
        ignore_symbols=dicts.ignore_symbols,
        dry_run=False,
        allow_unresolved_speakers=(job.mode == "general_novel"),
    )
    ver = run_structural_verification(job)
    summary = ver.to_markdown()
    if report.conflicts:
        conflict_lines = "\n".join(
            f"- 衝突: `{c.speaker}` × `{c.synthesis_text}` (喘ぎspan {c.moaning_span_ids} vs 通常span {c.normal_span_ids})"
            for c in report.conflicts
        )
        summary = f"### ❌ 衝突検出のためルール適用を中断しました\n{conflict_lines}\n\n" + summary
    return job, summary


def build_studio_app(
    *,
    layout: DriveLayout,
    engine: BaseTTSEngine,
    preset_manager: PresetManager,
) -> gr.Blocks:
    """Build the 3-tab low-cognitive-load Gradio Studio UI."""
    dicts_holder: dict[str, UserDictionaries] = {
        "dicts": load_user_dictionaries(layout.config)
    }
    state_holder: dict[str, Any] = {
        "job": None,
        "records": [],
    }

    def _get_dicts() -> UserDictionaries:
        return dicts_holder["dicts"]

    def _preset_choices() -> list[tuple[str, str]]:
        return preset_manager.dropdown_choices()

    def _default_preset_id() -> str | None:
        choices = _preset_choices()
        return choices[0][1] if choices else None

    def _style_choices() -> list[str]:
        styles = _get_dicts().caption_presets.get("oneshot_style_presets", {})
        if isinstance(styles, dict) and styles:
            return list(styles.keys())
        return ["通常", "喘ぎ（パターンC）", "囁き（耳元）"]

    def _drive_project_choices() -> list[str]:
        if not layout.projects.is_dir():
            return []
        return sorted(p.name for p in layout.projects.glob("*.json"))

    def _header_md() -> str:
        cnt = len(preset_manager.list_presets())
        return (
            "## 🎙️ Irodori-TTS Colab Studio\n"
            f"**環境**: {engine.gpu.summary_text} ｜ **モデル**: `{engine.profile.label}` "
            f"(`{engine.profile.model_precision}`) ｜ **登録プリセット**: {cnt}名 "
            f"（`{layout.presets}`）"
        )

    blocks_kwargs: dict[str, Any] = {"title": "Irodori-TTS Colab Studio"}
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        header_md = gr.Markdown(_header_md(), elem_classes=["studio-header"])

        with gr.Tabs():
            # ================================================================
            # TAB 1: ONE-SHOT SYNTHESIS
            # ================================================================
            with gr.Tab("🎙️ ワンショット音声作成"):
                with gr.Row():
                    with gr.Column(scale=6):
                        with gr.Row():
                            os_preset = gr.Dropdown(
                                label="プリセット音声（キャラクター切替）",
                                choices=_preset_choices(),
                                value=_default_preset_id(),
                                interactive=True,
                                scale=5,
                            )
                            os_reload_presets_btn = gr.Button("🔄 Drive再読込", scale=1)
                        os_preview_audio = gr.Audio(
                            label="選択中キャラの参照サンプル試聴",
                            value=(
                                str(preset_manager.get_preview_clip(_default_preset_id()))
                                if _default_preset_id()
                                and preset_manager.get_preview_clip(_default_preset_id())
                                else None
                            ),
                            type="filepath",
                            interactive=False,
                        )
                        os_text = gr.Textbox(
                            label="読み上げテキスト",
                            placeholder="任意のセリフや文章を入力してください（絵文字ボタンで演出を追加できます）",
                            lines=4,
                        )
                        with gr.Row():
                            os_style = gr.Dropdown(
                                label="演出スタイル",
                                choices=_style_choices(),
                                value=_style_choices()[0],
                                scale=2,
                            )
                            os_format = gr.Radio(
                                label="出力形式",
                                choices=[("WAV (48kHz)", "wav"), ("MP3", "mp3"), ("OGG", "ogg")],
                                value="wav",
                                scale=2,
                            )

                        with gr.Accordion("✨ 絵文字クイック挿入（Irodori公式対応）", open=False):
                            with gr.Row():
                                for emoji, desc in QUICK_EMOJIS[:6]:
                                    btn = gr.Button(f"{emoji} {desc}", size="sm", elem_classes=["emoji-btn"])
                                    btn.click(
                                        fn=lambda cur, em=emoji: (cur or "") + em,
                                        inputs=[os_text],
                                        outputs=[os_text],
                                    )
                            with gr.Row():
                                for emoji, desc in QUICK_EMOJIS[6:]:
                                    btn = gr.Button(f"{emoji} {desc}", size="sm", elem_classes=["emoji-btn"])
                                    btn.click(
                                        fn=lambda cur, em=emoji: (cur or "") + em,
                                        inputs=[os_text],
                                        outputs=[os_text],
                                    )

                        with gr.Accordion("⚙️ 詳細設定（バックエンド・上級者向け）", open=False):
                            os_apply_note = gr.Checkbox(
                                label="note前処理を適用（伏せ字置換・キス音👅・記号除去・オホ声/ちゅっ）",
                                value=True,
                            )
                            with gr.Row():
                                os_seed = gr.Number(label="Seed", value=42, precision=0)
                                os_trunc = gr.Slider(
                                    label="Truncation Factor",
                                    minimum=0.5,
                                    maximum=1.0,
                                    step=0.05,
                                    value=0.85,
                                )
                                os_dur_scale = gr.Slider(
                                    label="話速 / 長さ倍率",
                                    minimum=0.7,
                                    maximum=1.4,
                                    step=0.05,
                                    value=1.0,
                                )
                            with gr.Row():
                                os_steps = gr.Number(
                                    label="Sampling Steps (0=モデル既定)", value=0, precision=0
                                )
                                os_cfg_text = gr.Slider(label="CFG Text", minimum=1.0, maximum=7.0, step=0.5, value=3.0)
                                os_cfg_cap = gr.Slider(label="CFG Caption", minimum=1.0, maximum=7.0, step=0.5, value=3.0)
                                os_cfg_spk = gr.Slider(label="CFG Speaker", minimum=1.0, maximum=9.0, step=0.5, value=5.0)
                            os_cap_override = gr.Textbox(
                                label="キャプション手動上書き（空欄ならプリセット設定を使用）",
                                placeholder="例: 若い女性の声。息を乱し、熱っぽく潤んだ響きで話す。",
                                lines=2,
                            )

                        os_generate_btn = gr.Button("🔊 音声を生成", variant="primary", size="lg")

                    with gr.Column(scale=5):
                        os_out_audio = gr.Audio(label="生成音声プレイヤー（試聴）", type="filepath")
                        os_download = gr.File(label="ローカル保存用ダウンロード")
                        os_info = gr.Markdown("テキストを入力して「音声を生成」を押してください。")

                def _on_os_preset_change(pid: str | None) -> str | None:
                    if not pid:
                        return None
                    clip = preset_manager.get_preview_clip(pid)
                    return str(clip) if clip else None

                os_preset.change(_on_os_preset_change, inputs=[os_preset], outputs=[os_preview_audio])

                def _on_os_generate(
                    text: str,
                    pid: str | None,
                    style: str,
                    fmt: AudioFormat,
                    apply_note: bool,
                    seed: float,
                    trunc: float,
                    dur_scale: float,
                    steps: float,
                    cfg_t: float,
                    cfg_c: float,
                    cfg_s: float,
                    cap_over: str,
                ):
                    try:
                        res = run_oneshot(
                            text=text,
                            preset_id=pid,
                            style_name=style,
                            export_format=fmt,
                            engine=engine,
                            preset_manager=preset_manager,
                            layout=layout,
                            dicts=_get_dicts(),
                            apply_note_transforms=apply_note,
                            seed=int(seed),
                            truncation_factor=float(trunc),
                            duration_scale=float(dur_scale),
                            num_steps=int(steps) if int(steps) > 0 else None,
                            cfg_scale_text=float(cfg_t),
                            cfg_scale_caption=float(cfg_c),
                            cfg_scale_speaker=float(cfg_s),
                            caption_override=cap_over or "",
                        )
                        warn_txt = (
                            "\n- ⚠️ " + "\n- ⚠️ ".join(res.warnings) if res.warnings else ""
                        )
                        info = (
                            f"### ✅ 生成完了（{res.duration_sec:.2f}秒 / 処理 {res.elapsed_sec:.2f}秒）\n"
                            f"- **合成テキスト**: `{res.synthesis_text}`\n"
                            f"- **適用キャプション**: {res.effective_caption or '(なし)'}\n"
                            f"- **Seed**: `{res.used_seed}`\n"
                            f"- **Drive保存パス**: `{res.audio_path}`"
                            f"{warn_txt}"
                        )
                        return str(res.audio_path), str(res.audio_path), info
                    except Exception as exc:
                        return None, None, f"### ❌ エラー\n```\n{exc}\n```"

                os_generate_btn.click(
                    _on_os_generate,
                    inputs=[
                        os_text,
                        os_preset,
                        os_style,
                        os_format,
                        os_apply_note,
                        os_seed,
                        os_trunc,
                        os_dur_scale,
                        os_steps,
                        os_cfg_text,
                        os_cfg_cap,
                        os_cfg_spk,
                        os_cap_override,
                    ],
                    outputs=[os_out_audio, os_download, os_info],
                )

            # ================================================================
            # TAB 2: NOVEL / SCRIPT BATCH STUDIO
            # ================================================================
            with gr.Tab("📖 小説・台本流し込み"):
                gr.Markdown(
                    "ローカルのAntigravityエージェントが作成した `script_job.json` を読み込むか、"
                    "下の欄へ小説本文を直接貼り付けて機械抽出＋手動微調整で一括音声化できます。"
                )

                with gr.Row():
                    with gr.Column(scale=5):
                        with gr.Group():
                            gr.Markdown("#### 入口A：Antigravity台本JSON読込（高品質R18推奨）")
                            nb_json_upload = gr.File(
                                label="script_job.json をアップロード",
                                file_types=[".json"],
                                type="filepath",
                            )
                            with gr.Row():
                                nb_drive_json = gr.Dropdown(
                                    label="または Drive/projects/ から選択",
                                    choices=_drive_project_choices(),
                                    interactive=True,
                                )
                                nb_load_drive_btn = gr.Button("📂 Drive台本を読込", size="sm")

                    with gr.Column(scale=7):
                        with gr.Group():
                            gr.Markdown("#### 入口B：小説本文を直接貼り付け（UI単体・機械前処理）")
                            nb_novel_text = gr.Textbox(
                                label="小説本文（場面転換は <<<SCENE>>> または ＊＊＊）",
                                placeholder="「ここにセリフを入れます」\n地の文の文字数から自動で間（gap_after）を計算します。\n（心の声も自動で抽出されます）",
                                lines=6,
                            )
                            with gr.Row():
                                nb_project_name = gr.Textbox(
                                    label="プロジェクト名",
                                    value="novel_session",
                                    scale=2,
                                )
                                nb_mode = gr.Radio(
                                    label="抽出モード",
                                    choices=[
                                        ("R18厳格 (note仕様: 地の文スキップ)", "r18_strict"),
                                        ("一般小説 (地の文も読む)", "general_novel"),
                                    ],
                                    value="r18_strict",
                                    scale=3,
                                )
                            with gr.Row():
                                nb_default_speaker = gr.Dropdown(
                                    label="既定話者（セリフ・心情・キス擬音）",
                                    choices=_preset_choices(),
                                    value=_default_preset_id(),
                                )
                                nb_narrator_speaker = gr.Dropdown(
                                    label="ナレーター話者（一般小説モード時）",
                                    choices=_preset_choices(),
                                    value=_default_preset_id(),
                                )
                                nb_extract_btn = gr.Button("📝 本文から台本を抽出", variant="secondary")

                nb_status_md = gr.Markdown("台本を読み込むか、本文を抽出してください。")

                df_kwargs: dict[str, Any] = {
                    "label": "台本プレビュー＆微調整テーブル（話者・喘ぎON/OFF・間・seedを直接編集可能）",
                    "headers": ["span_id", "種別", "話者", "喘ぎ", "表示テキスト", "合成テキスト", "間(秒)", "seed"],
                    "datatype": ["number", "str", "str", "bool", "str", "str", "number", "str"],
                    "interactive": True,
                    "wrap": True,
                }
                df_sig = inspect.signature(gr.Dataframe.__init__).parameters
                if "column_count" in df_sig:
                    df_kwargs["column_count"] = 8
                else:
                    df_kwargs["col_count"] = (8, "fixed")
                nb_table = gr.Dataframe(**df_kwargs)

                with gr.Row():
                    nb_sync_btn = gr.Button("✅ テーブル編集を反映・パターンC再計算＆衝突検査")
                    nb_export_format = gr.Radio(
                        label="出力形式",
                        choices=[("WAV (48kHz)", "wav"), ("MP3", "mp3"), ("OGG", "ogg")],
                        value="wav",
                    )
                    nb_run_btn = gr.Button("🚀 一括生成（冪等・途中再開対応）", variant="primary", size="lg")

                with gr.Row():
                    with gr.Column(scale=6):
                        nb_merged_audio = gr.Audio(label="結合音声プレイヤー（間入り全体試聴）", type="filepath")
                        with gr.Row():
                            nb_merged_dl = gr.File(label="結合音声ダウンロード")
                            nb_zip_dl = gr.File(label="個別チャンク素材＋マニフェストZIPダウンロード")
                    with gr.Column(scale=6):
                        nb_chunk_selector = gr.Dropdown(
                            label="チャンク別試聴セレクタ",
                            choices=[],
                            interactive=True,
                        )
                        nb_chunk_audio = gr.Audio(label="選択チャンク個別プレイヤー", type="filepath")
                        with gr.Row():
                            nb_regen_chunk_idx = gr.Number(
                                label="個別再生成チャンク番号", value=1, precision=0
                            )
                            nb_regen_btn = gr.Button("🔄 このチャンクだけ再生成")
                            nb_verify_btn = gr.Button("🔍 内容照合（独立再生成ハッシュ検証）")
                        nb_verify_md = gr.Markdown("")

                def _load_job_object(job: ScriptJob):
                    state_holder["job"] = job
                    state_holder["records"] = []
                    ver = run_structural_verification(job)
                    return (
                        job.project_name,
                        _job_to_table_rows(job),
                        ver.to_markdown(),
                    )

                def _on_upload_json(file_path: str | None):
                    if not file_path:
                        return gr.update(), gr.update(), "JSONファイルを選択してください。"
                    try:
                        job = ScriptJob.load_json(file_path)
                        return _load_job_object(job)
                    except Exception as exc:
                        return gr.update(), gr.update(), f"❌ JSON読込エラー: {exc}"

                def _on_load_drive_json(filename: str | None):
                    if not filename:
                        return gr.update(), gr.update(), "Driveのプロジェクトを選択してください。"
                    path = layout.projects / filename
                    return _on_upload_json(str(path))

                nb_json_upload.change(
                    _on_upload_json,
                    inputs=[nb_json_upload],
                    outputs=[nb_project_name, nb_table, nb_status_md],
                )
                nb_load_drive_btn.click(
                    _on_load_drive_json,
                    inputs=[nb_drive_json],
                    outputs=[nb_project_name, nb_table, nb_status_md],
                )

                def _on_extract_novel(
                    novel_text: str,
                    project_name: str,
                    mode: str,
                    default_pid: str | None,
                    narrator_pid: str | None,
                ):
                    if not novel_text.strip():
                        return [], "⚠️ 小説本文を入力してください。"
                    dicts = _get_dicts()
                    speakers = _speakers_from_presets(preset_manager)
                    def_preset = preset_manager.resolve_speaker(default_pid) if default_pid else None
                    nar_preset = preset_manager.resolve_speaker(narrator_pid) if narrator_pid else None
                    default_sp = def_preset.display_name if def_preset else ""
                    narrator_sp = nar_preset.display_name if nar_preset else default_sp

                    job = extract_novel_to_job(
                        novel_text,
                        project_name=project_name.strip() or "novel_session",
                        mode=mode,  # type: ignore[arg-type]
                        speakers=speakers,
                        default_speaker=default_sp,
                        narrator_speaker=narrator_sp,
                        replacement_table=dicts.replacement_table,
                        ignore_symbols=dicts.ignore_symbols,
                        auto_assign_default_speaker=True,
                    )
                    # Automatically apply mechanical Condition ② moaning detection so preview is ready
                    apply_moaning_rules(
                        job,
                        cond1_span_ids=[],
                        moaning_lexicon=dicts.moaning_lexicon,
                        replacement_table=dicts.replacement_table,
                        ignore_symbols=dicts.ignore_symbols,
                        dry_run=False,
                        allow_unresolved_speakers=(mode == "general_novel"),
                    )
                    state_holder["job"] = job
                    state_holder["records"] = []
                    ver = run_structural_verification(job)
                    return _job_to_table_rows(job), ver.to_markdown()

                nb_extract_btn.click(
                    _on_extract_novel,
                    inputs=[nb_novel_text, nb_project_name, nb_mode, nb_default_speaker, nb_narrator_speaker],
                    outputs=[nb_table, nb_status_md],
                )

                def _on_sync_table(table_data: Any):
                    job: ScriptJob | None = state_holder.get("job")
                    if job is None:
                        return gr.update(), "先に台本を読み込むか本文を抽出してください。"
                    job, summary = _sync_table_into_job(job, table_data, _get_dicts(), preset_manager)
                    state_holder["job"] = job
                    return _job_to_table_rows(job), summary

                nb_sync_btn.click(_on_sync_table, inputs=[nb_table], outputs=[nb_table, nb_status_md])

                def _run_batch_common(
                    table_data: Any,
                    project_name: str,
                    fmt: AudioFormat,
                    force_chunks: set[int] | None,
                    progress: gr.Progress = gr.Progress(),
                ):
                    job: ScriptJob | None = state_holder.get("job")
                    if job is None:
                        return None, None, None, gr.update(choices=[], value=None), "❌ 台本がありません。"
                    if project_name.strip():
                        job.project_name = project_name.strip()
                    job, _ = _sync_table_into_job(job, table_data, _get_dicts(), preset_manager)
                    state_holder["job"] = job

                    def _cb(cur: int, total: int, msg: str) -> None:
                        progress((cur, total), desc=msg)

                    try:
                        res = run_script_batch(
                            job=job,
                            export_format=fmt,
                            engine=engine,
                            preset_manager=preset_manager,
                            layout=layout,
                            force_regenerate_chunks=force_chunks,
                            progress_cb=_cb,
                        )
                        state_holder["records"] = res.records
                        chunk_choices = [
                            (
                                f"#{r.chunk_index:03d} [{r.speaker}{'/喘ぎ' if r.is_moaning else ''}] {r.synthesis_text[:28]}",
                                str(r.wav_path),
                            )
                            for r in res.records
                        ]
                        status = (
                            f"### ✅ 一括生成完了（合計 {res.total_duration_sec:.1f}秒 / 処理 {res.elapsed_sec:.1f}秒）\n"
                            f"- **新規生成**: {res.generated_count} チャンク / **キャッシュ再利用**: {res.reused_count} チャンク\n"
                            f"- **Drive保存先**: `{res.project_dir}`\n\n"
                            f"{res.structural_report_md}"
                        )
                        return (
                            str(res.merged_audio_path),
                            str(res.merged_audio_path),
                            str(res.zip_path),
                            gr.update(
                                choices=chunk_choices,
                                value=chunk_choices[0][1] if chunk_choices else None,
                            ),
                            status,
                        )
                    except Exception as exc:
                        return None, None, None, gr.update(), f"### ❌ 生成エラー\n```\n{exc}\n```"

                nb_run_btn.click(
                    lambda tbl, pname, fmt, progress=gr.Progress(): _run_batch_common(
                        tbl, pname, fmt, None, progress
                    ),
                    inputs=[nb_table, nb_project_name, nb_export_format],
                    outputs=[nb_merged_audio, nb_merged_dl, nb_zip_dl, nb_chunk_selector, nb_status_md],
                )

                nb_regen_btn.click(
                    lambda tbl, pname, fmt, idx, progress=gr.Progress(): _run_batch_common(
                        tbl, pname, fmt, {int(idx)}, progress
                    ),
                    inputs=[nb_table, nb_project_name, nb_export_format, nb_regen_chunk_idx],
                    outputs=[nb_merged_audio, nb_merged_dl, nb_zip_dl, nb_chunk_selector, nb_status_md],
                )

                nb_chunk_selector.change(
                    lambda path: path,
                    inputs=[nb_chunk_selector],
                    outputs=[nb_chunk_audio],
                )

                def _on_verify_content():
                    job: ScriptJob | None = state_holder.get("job")
                    records: list[ChunkAudioRecord] = state_holder.get("records") or []
                    if job is None or not records:
                        return "⚠️ 先に一括生成を実行してから内容照合を行ってください。"
                    rep = verify_batch_contents(
                        job=job,
                        records=records,
                        engine=engine,
                        preset_manager=preset_manager,
                    )
                    return rep.to_markdown()

                nb_verify_btn.click(_on_verify_content, outputs=[nb_verify_md])

            # ================================================================
            # TAB 3: PRESETS, R18 DICTIONARIES, AND GPU / MODEL SETTINGS
            # ================================================================
            with gr.Tab("🎭 プリセット・辞書・環境設定"):
                with gr.Accordion("🎤 キャラクタープリセット編集＆新規追加", open=True):
                    with gr.Row():
                        with gr.Column(scale=6):
                            pm_select = gr.Dropdown(
                                label="編集するプリセット",
                                choices=_preset_choices(),
                                value=_default_preset_id(),
                            )
                            pm_preview = gr.Audio(
                                label="参照音声試聴",
                                value=(
                                    str(preset_manager.get_preview_clip(_default_preset_id()))
                                    if _default_preset_id()
                                    and preset_manager.get_preview_clip(_default_preset_id())
                                    else None
                                ),
                                type="filepath",
                                interactive=False,
                            )
                            pm_normal_cap = gr.Textbox(label="通常キャプション", lines=2)
                            pm_moan_cap = gr.Textbox(label="喘ぎ専用キャプション", lines=2)
                            pm_seed = gr.Number(label="既定Seed", value=42, precision=0)
                            pm_save_btn = gr.Button("💾 キャプション・SeedをDriveへ保存", variant="primary")
                            pm_msg = gr.Markdown("")

                        with gr.Column(scale=6):
                            gr.Markdown("#### 新規キャラクター音声プリセットを追加")
                            new_game = gr.Textbox(label="作品名 / カテゴリ", value="Custom")
                            new_speaker = gr.Textbox(label="話者名", placeholder="例: ヒロインA")
                            new_files = gr.File(
                                label="参照音声ファイル（複数短クリップ計30〜90秒推奨）",
                                file_count="multiple",
                                type="filepath",
                            )
                            new_add_btn = gr.Button("➕ プリセットを追加登録")
                            new_add_msg = gr.Markdown("")

                with gr.Accordion("📚 R18辞書設定（Drive/config/ へ永続保存）", open=False):
                    d_init = _get_dicts()
                    dict_rep_yaml = gr.Code(
                        label="伏せ字置換表 (replacement_table.yaml)",
                        language="yaml",
                        value=yaml.safe_dump(
                            {"replacements": d_init.replacement_table},
                            allow_unicode=True,
                            sort_keys=False,
                        ),
                    )
                    dict_lex_yaml = gr.Code(
                        label="喘ぎ固有セリフ語彙 (moaning_lexicon.yaml)",
                        language="yaml",
                        value=yaml.safe_dump(
                            {"terms": d_init.moaning_lexicon},
                            allow_unicode=True,
                            sort_keys=False,
                        ),
                    )
                    dict_sym_yaml = gr.Code(
                        label="読み上げない記号 (ignore_symbols.yaml)",
                        language="yaml",
                        value=yaml.safe_dump(
                            {"symbols": d_init.ignore_symbols},
                            allow_unicode=True,
                            sort_keys=False,
                        ),
                    )
                    dict_save_btn = gr.Button("💾 辞書をDriveへ保存")
                    dict_save_msg = gr.Markdown("")

                with gr.Accordion("🖥️ GPU自動識別・モデル切替・潜在キャッシュ管理", open=False):
                    env_status_md = gr.Markdown(engine.status_markdown())
                    profile_choices = [("自動最適 (GPU判定)", "auto")] + [
                        (p.label, p.key) for p in MODEL_PRESETS.values()
                    ]
                    with gr.Row():
                        env_profile_dd = gr.Dropdown(
                            label="モデル品質プロファイル切替",
                            choices=profile_choices,
                            value=engine.profile.preset_key,
                        )
                        env_switch_btn = gr.Button("🔁 モデルを切替ロード", variant="secondary")
                        env_warmup_btn = gr.Button("⚡ 全プリセット潜在 (.pt) を一括事前計算")
                    env_action_msg = gr.Markdown("")

                def _load_preset_fields(pid: str | None):
                    if not pid:
                        return None, "", "", 42
                    p = preset_manager.get_preset(pid)
                    clip = preset_manager.get_preview_clip(pid)
                    return str(clip) if clip else None, p.normal_caption, p.moaning_caption, p.default_seed

                pm_select.change(
                    _load_preset_fields,
                    inputs=[pm_select],
                    outputs=[pm_preview, pm_normal_cap, pm_moan_cap, pm_seed],
                )

                def _on_save_preset(pid: str | None, ncap: str, mcap: str, seed_v: float):
                    if not pid:
                        return "⚠️ プリセットを選択してください。"
                    preset_manager.update_preset(
                        pid,
                        normal_caption=ncap,
                        moaning_caption=mcap,
                        default_seed=int(seed_v),
                    )
                    return f"✅ `{pid}` のキャプション・SeedをDriveへ保存しました。"

                pm_save_btn.click(
                    _on_save_preset,
                    inputs=[pm_select, pm_normal_cap, pm_moan_cap, pm_seed],
                    outputs=[pm_msg],
                )

                def _on_add_preset(game: str, spk: str, files: list[str] | None):
                    try:
                        created = preset_manager.create_custom_preset(
                            speaker_name=spk,
                            game_title=game,
                            audio_files=files or [],
                        )
                        choices = _preset_choices()
                        return (
                            f"✅ 新規プリセット `{created.display_name}` を追加しました。",
                            gr.update(choices=choices, value=created.preset_id),
                            gr.update(choices=choices, value=created.preset_id),
                            gr.update(choices=choices),
                            gr.update(choices=choices),
                        )
                    except Exception as exc:
                        return (
                            f"❌ 追加エラー: {exc}",
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                        )

                new_add_btn.click(
                    _on_add_preset,
                    inputs=[new_game, new_speaker, new_files],
                    outputs=[new_add_msg, pm_select, os_preset, nb_default_speaker, nb_narrator_speaker],
                )

                def _on_save_dicts(rep_txt: str, lex_txt: str, sym_txt: str):
                    try:
                        rep = yaml.safe_load(rep_txt) or {}
                        lex = yaml.safe_load(lex_txt) or {}
                        sym = yaml.safe_load(sym_txt) or {}
                        cur = _get_dicts()
                        updated = UserDictionaries(
                            replacement_table=dict(rep.get("replacements") or {}),
                            moaning_lexicon=[str(x) for x in (lex.get("terms") or []) if str(x).strip()],
                            ignore_symbols=[str(x) for x in (sym.get("symbols") or []) if str(x)],
                            caption_presets=cur.caption_presets,
                        )
                        save_user_dictionaries(layout.config, updated)
                        dicts_holder["dicts"] = updated
                        return "✅ R18辞書をGoogle Driveへ保存しました。"
                    except Exception as exc:
                        return f"❌ YAML構文エラー: {exc}"

                dict_save_btn.click(
                    _on_save_dicts,
                    inputs=[dict_rep_yaml, dict_lex_yaml, dict_sym_yaml],
                    outputs=[dict_save_msg],
                )

                def _on_switch_profile(choice: str):
                    try:
                        engine.switch_profile(choice)
                        return (
                            _header_md(),
                            engine.status_markdown(),
                            f"✅ モデルを `{engine.profile.label}` へ切り替えました。",
                        )
                    except Exception as exc:
                        return gr.update(), gr.update(), f"❌ モデル切替エラー: {exc}"

                env_switch_btn.click(
                    _on_switch_profile,
                    inputs=[env_profile_dd],
                    outputs=[header_md, env_status_md, env_action_msg],
                )

                def _on_warmup_latents(progress: gr.Progress = gr.Progress()):
                    presets = preset_manager.list_presets()
                    if not presets:
                        return "⚠️ プリセットが登録されていません。"
                    built = 0
                    cached = 0
                    for idx, p in enumerate(presets, start=1):
                        progress((idx, len(presets)), desc=f"潜在キャッシュ確認: {p.display_name}")
                        if preset_manager.has_valid_latent(p.preset_id, engine.codec_repo):
                            cached += 1
                        else:
                            preset_manager.ensure_latent(p.preset_id, engine)
                            built += 1
                    return f"✅ 完了：新規キャッシュ生成 {built} 件 / 既存再利用 {cached} 件（全 {len(presets)} キャラ）"

                env_warmup_btn.click(_on_warmup_latents, outputs=[env_action_msg])

                # Initialize first preset fields on page load
                demo.load(
                    _load_preset_fields,
                    inputs=[pm_select],
                    outputs=[pm_preview, pm_normal_cap, pm_moan_cap, pm_seed],
                )

                def _on_reload_presets():
                    preset_manager.reload()
                    choices = _preset_choices()
                    first_id = choices[0][1] if choices else None
                    preview_clip = (
                        str(preset_manager.get_preview_clip(first_id))
                        if first_id and preset_manager.get_preview_clip(first_id)
                        else None
                    )
                    return (
                        _header_md(),
                        gr.update(choices=choices, value=first_id),
                        preview_clip,
                        gr.update(choices=choices, value=first_id),
                        gr.update(choices=choices, value=first_id),
                        gr.update(choices=choices, value=first_id),
                    )

                os_reload_presets_btn.click(
                    _on_reload_presets,
                    outputs=[
                        header_md,
                        os_preset,
                        os_preview_audio,
                        nb_default_speaker,
                        nb_narrator_speaker,
                        pm_select,
                    ],
                )

    return demo


def build_allowed_paths(layout: DriveLayout, raw_drive_root: str | Path | None = None) -> list[str]:
    """Return deduplicated allowed_paths for Gradio launch() so Google Drive files can be served."""
    candidates: list[Path] = [
        layout.root,
        layout.presets,
        layout.outputs,
        layout.projects,
    ]
    if raw_drive_root is not None:
        raw_p = Path(raw_drive_root).expanduser()
        candidates.append(raw_p)
        candidates.append(raw_p / "presets")
        candidates.append(raw_p / "outputs")

    seen: set[str] = set()
    allowed: list[str] = []
    for path in candidates:
        for variant in (str(path), str(path.resolve())):
            if variant not in seen:
                seen.add(variant)
                allowed.append(variant)
    return allowed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Launch Irodori-TTS Colab Studio Gradio UI.")
    parser.add_argument("--drive-root", default=os.environ.get("IRODORI_DRIVE_ROOT", str(DEFAULT_DRIVE_ROOT)))
    parser.add_argument("--profile", default=os.environ.get("IRODORI_MODEL_PROFILE", "auto"))
    parser.add_argument("--server-name", default="0.0.0.0")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--auth-user", default=os.environ.get("GRADIO_USER", "irodori"))
    parser.add_argument("--auth-pass", default=os.environ.get("GRADIO_PASS", ""))
    parser.add_argument("--no-auth", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Use MockTTSEngine for local UI testing.")
    args = parser.parse_args(argv)

    layout = ensure_layout(args.drive_root, template_dir=_template_dir_default())
    configure_environment_caches(layout)
    preset_manager = PresetManager(layout.presets)

    if args.mock:
        engine: BaseTTSEngine = MockTTSEngine(profile_choice=args.profile)
    else:
        engine = IrodoriTTSEngine(profile_choice=args.profile)

    auth: tuple[str, str] | None = None
    if not args.no_auth:
        user = (args.auth_user or "irodori").strip()
        passwd = (args.auth_pass or "").strip()
        if not passwd:
            passwd = secrets.token_urlsafe(12)
        auth = (user, passwd)
        print("=" * 64)
        print("🔐 Gradio Login Credentials (認証情報)")
        print(f"   Username : {user}")
        print(f"   Password : {passwd}")
        print("=" * 64, flush=True)

    app = build_studio_app(layout=layout, engine=engine, preset_manager=preset_manager)
    allowed_paths = build_allowed_paths(layout, raw_drive_root=args.drive_root)
    launch_kwargs: dict[str, Any] = {
        "server_name": args.server_name,
        "server_port": args.server_port,
        "share": args.share,
        "auth": auth,
        "allowed_paths": allowed_paths,
        "show_error": True,
    }
    if "css" in inspect.signature(app.launch).parameters:
        launch_kwargs["css"] = CUSTOM_CSS
    app.queue(default_concurrency_limit=1).launch(**launch_kwargs)


if __name__ == "__main__":
    main()
