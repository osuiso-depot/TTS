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
from ..preset_manager import DEFAULT_MOANING_CAPTION, DEFAULT_NORMAL_CAPTION, PresetManager
from ..script_spec.extractor import extract_novel_to_job
from ..script_spec.moaning_rules import apply_moaning_rules
from ..script_spec.schema import ScriptJob, SpeakerSpec
from ..script_spec.verifier import run_structural_verification
from ..setting_preset_manager import (
    SettingPreset,
    SettingPresetManager,
    resolve_unified_speaker_ref,
    unified_speaker_choices,
    voice_preset_to_speaker_spec,
)
from ..tts_engine import BaseTTSEngine, IrodoriTTSEngine, MockTTSEngine

# Irodori-TTS v5 frequent delivery / non-verbal inline tags (insert_text, button_label)
V5_QUICK_TAGS: list[tuple[str, str]] = [
    ("[pause]", "[pause] 間"),
    ("[soft inhalation]", "吸気"),
    ("[soft exhale]", "吐息"),
    ("[soft breathy giggle]", "くすくす笑い"),
    ("[breathy, panting, aroused]", "喘ぎ・熱っぽさ"),
    ("[heavy breathing, trembling]", "荒い息・震え"),
    ("[intimate, soft breathy]", "耳元・親密"),
    ("[hesitant, shy]", "照れ・ためらい"),
    ("[gentle, reassuring]", "優しく"),
    ("[tearful, trembling]", "涙声・震え"),
    ("[amused]", "楽しげ"),
    ("[calm, measured narration]", "落ち着き朗読"),
]

# Irodori-TTS v5 built-in 7 scoped span tags (open_close_template, button_label)
V5_SCOPED_TAGS: list[tuple[str, str]] = [
    ("<whisper></whisper>", "<whisper> 囁き"),
    ("<soft></soft>", "<soft> 弱く"),
    ("<slow></slow>", "<slow> ゆっくり"),
    ("<fast></fast>", "<fast> 速く"),
    ("<emphasis></emphasis>", "<emphasis> 強調"),
    ("<stress></stress>", "<stress> アクセント"),
    ("<forceful></forceful>", "<forceful> 力強く"),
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


def _speakers_from_presets(
    pm: PresetManager,
    spm: SettingPresetManager | None = None,
) -> dict[str, SpeakerSpec]:
    specs: dict[str, SpeakerSpec] = {}
    for p in pm.list_presets():
        specs[p.display_name] = voice_preset_to_speaker_spec(p)
    if spm is not None:
        for sp in spm.list_presets():
            specs[sp.display_name] = spm.to_speaker_spec(sp, pm)
    return specs


def _job_speaker_names(job: ScriptJob | None) -> list[str]:
    if job is None:
        return []
    seen: list[str] = []
    for sp in job.spans:
        if sp.speaker not in ("", "SKIP", "要確認") and sp.speaker not in seen:
            seen.append(sp.speaker)
    for name in job.speakers:
        if name not in ("", "SKIP", "要確認") and name not in seen:
            seen.append(name)
    return seen


def _format_job_speakers_summary(
    job: ScriptJob | None,
    preset_manager: PresetManager,
    setting_preset_manager: SettingPresetManager,
) -> str:
    if job is None:
        return "台本を読み込むか本文を抽出すると、話者ごとの適用プリセットと詳細パラメータを確認・変更できます。"
    names = _job_speaker_names(job)
    if not names:
        return "有効な話者がまだ割り当てられていません。"
    lines = ["**現在の話者別設定:**"]
    for name in names:
        spec = job.speakers.get(name)
        if spec is None:
            lines.append(f"- `{name}`: （未登録・既定値で推論）")
            continue
        if spec.setting_preset_id:
            sp_obj = setting_preset_manager.resolve_preset(spec.setting_preset_id)
            badge = f"⭐ 設定プリセット `{sp_obj.display_name if sp_obj else spec.setting_preset_id}`"
        elif spec.preset_id:
            vp_obj = preset_manager.resolve_speaker(spec.preset_id)
            badge = f"🎤 ベース音声 `{vp_obj.display_name if vp_obj else spec.preset_id}`"
        else:
            badge = "（参照音声なし）"
        trunc = spec.truncation_factor if spec.truncation_factor is not None else job.truncation_factor
        steps_txt = f"Steps={spec.num_steps}" if (spec.num_steps and spec.num_steps > 0) else "Steps=既定"
        lines.append(
            f"- **`{name}`** → {badge} ｜ 話速 `x{spec.duration_scale:.2f}` / Seed `{spec.default_seed}` / "
            f"Trunc `{trunc:.2f}` / `{steps_txt}` / "
            f"CFG `({spec.cfg_scale_text:.1f}/{spec.cfg_scale_caption:.1f}/{spec.cfg_scale_speaker:.1f})`"
        )
    return "\n".join(lines)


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
    setting_preset_manager: SettingPresetManager | None = None,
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

        # Register speaker metadata if matched to a setting preset or base voice preset
        if speaker_val not in job.speakers and speaker_val not in ("SKIP", "要確認"):
            resolved = resolve_unified_speaker_ref(
                speaker_val,
                preset_manager,
                setting_preset_manager,
                speaker_name=speaker_val,
            )
            if resolved is not None:
                _, spec = resolved
                job.speakers[speaker_val] = spec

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
    setting_preset_manager: SettingPresetManager | None = None,
) -> gr.Blocks:
    """Build the 3-tab low-cognitive-load Gradio Studio UI."""
    spm = setting_preset_manager or SettingPresetManager(layout.setting_presets)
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

    def _sp_voice_choices() -> list[tuple[str, str]]:
        return [("（参照音声なし）", "")] + _preset_choices()

    def _os_setting_choices() -> list[tuple[str, str]]:
        return spm.dropdown_choices(
            preset_manager,
            include_empty=True,
            empty_label="（未選択：手動 / ベース音声設定）",
        )

    def _sp_manage_choices() -> list[tuple[str, str]]:
        return spm.dropdown_choices(
            preset_manager,
            include_empty=True,
            empty_label="（新規作成）",
        )

    def _default_sp_manage_id() -> str:
        presets = spm.list_presets()
        return presets[0].setting_id if presets else ""

    def _unified_choices() -> list[tuple[str, str]]:
        return unified_speaker_choices(preset_manager, spm)

    def _default_unified_ref() -> str | None:
        choices = _unified_choices()
        return choices[0][1] if choices else None

    def _os_voice_choices() -> list[tuple[str, str]]:
        return _preset_choices() + [("（参照音声なし：Voice Design）", "")]

    def _legacy_v4_choices() -> list[tuple[str, str]]:
        legacy = SettingPresetManager.list_legacy_presets(layout.legacy_v4_setting_presets)
        return [
            (f"{p.display_name} ({p.voice_preset_id or '参照なし'})", p.setting_id)
            for p in legacy
        ]

    def _style_choices() -> list[str]:
        styles = _get_dicts().caption_presets.get("oneshot_style_presets", {})
        if isinstance(styles, dict) and styles:
            return list(styles.keys())
        return ["通常", "喘ぎ（v5タグ）", "囁き（耳元）"]

    def _drive_project_choices() -> list[str]:
        if not layout.projects.is_dir():
            return []
        return sorted(p.name for p in layout.projects.glob("*.json"))

    def _header_md() -> str:
        voice_cnt = len(preset_manager.list_presets())
        setting_cnt = len(spm.list_presets())
        v4_cnt = len(SettingPresetManager.list_legacy_presets(layout.legacy_v4_setting_presets))
        return (
            f"## 🎙️ Irodori-TTS {layout.engine_gen} Colab Studio\n"
            f"**環境**: {engine.gpu.summary_text} ｜ **モデル**: `{engine.profile.label}` "
            f"(`{engine.profile.model_precision}`) ｜ **ベース音声 (共有)**: {voice_cnt}名 ｜ "
            f"**{layout.engine_gen}設定プリセット**: {setting_cnt}件（v4既存: {v4_cnt}件）"
        )

    def _setting_summary_md(sp: SettingPreset | None) -> str:
        if sp is None:
            return (
                "ベース音声プリセット（v4/v5共有）から自由に調整できます。"
                "お気に入りの設定ができたら右側の保存欄から **v5設定プリセット** として保存してください。"
            )
        notes_part = f" ｜ メモ: {sp.notes}" if sp.notes else ""
        voice_cap_line = (
            f"\n- Voice Caption (参照なし時): {sp.voice_caption}"
            if sp.voice_caption.strip()
            else ""
        )
        return (
            f"⭐ **v5設定プリセット適用中: `{sp.display_name}`**（{sp.summary_line(preset_manager)}）{notes_part}\n\n"
            f"- 通常 Style Caption: {sp.normal_caption or '(未設定)'}\n"
            f"- 喘ぎ Style Caption: {sp.moaning_caption or '(未設定)'}"
            f"{voice_cap_line}"
        )

    blocks_kwargs: dict[str, Any] = {"title": f"Irodori-TTS {layout.engine_gen} Colab Studio"}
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
                        with gr.Group():
                            with gr.Row():
                                os_setting_preset = gr.Dropdown(
                                    label="🎭 設定プリセット（オリジナルキャラ設定を復元）",
                                    choices=_os_setting_choices(),
                                    value="",
                                    interactive=True,
                                    scale=5,
                                )
                                os_reload_presets_btn = gr.Button("🔄 Drive再読込", scale=1)
                            os_setting_summary = gr.Markdown(_setting_summary_md(None))

                        with gr.Row():
                            os_preset = gr.Dropdown(
                                label="🎤 ベース音声プリセット（v4/v5共有・空欄でVoice Design）",
                                choices=_os_voice_choices(),
                                value=_default_preset_id() or "",
                                interactive=True,
                                scale=4,
                            )
                            os_load_base_btn = gr.Button("📋 ベース既定値を読込", scale=2)

                        os_preview_audio = gr.Audio(
                            label="選択中ベース音声の参照サンプル試聴",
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
                            label="読み上げテキスト（v5インラインタグ [...] / <whisper> 等に対応）",
                            placeholder="任意のセリフや文章を入力してください（下のタグボタンで演技・息遣いを挿入できます）",
                            lines=4,
                        )
                        with gr.Row():
                            os_style = gr.Dropdown(
                                label="演出スタイル（v5タグ＋Style Caption）",
                                choices=_style_choices(),
                                value=_style_choices()[0],
                                scale=2,
                            )
                            os_apply_style_params_btn = gr.Button(
                                "✨ 推奨パラメータ反映",
                                size="sm",
                                scale=1,
                            )
                            os_format = gr.Radio(
                                label="出力形式",
                                choices=[("WAV (48kHz)", "wav"), ("MP3", "mp3"), ("OGG", "ogg")],
                                value="wav",
                                scale=2,
                            )

                        with gr.Accordion("✨ v5 タグクイック挿入（自由タグ [...] / スコープタグ <tag>）", open=False):
                            with gr.Row():
                                for tag_tok, desc in V5_QUICK_TAGS[:6]:
                                    btn = gr.Button(desc, size="sm", elem_classes=["emoji-btn"])
                                    btn.click(
                                        fn=lambda cur, tok=tag_tok: (cur or "") + tok,
                                        inputs=[os_text],
                                        outputs=[os_text],
                                    )
                            with gr.Row():
                                for tag_tok, desc in V5_QUICK_TAGS[6:]:
                                    btn = gr.Button(desc, size="sm", elem_classes=["emoji-btn"])
                                    btn.click(
                                        fn=lambda cur, tok=tag_tok: (cur or "") + tok,
                                        inputs=[os_text],
                                        outputs=[os_text],
                                    )
                            with gr.Row():
                                for scope_tok, label in V5_SCOPED_TAGS:
                                    btn = gr.Button(label, size="sm", elem_classes=["emoji-btn"])
                                    btn.click(
                                        fn=lambda cur, tok=scope_tok: (cur or "") + tok,
                                        inputs=[os_text],
                                        outputs=[os_text],
                                    )

                        with gr.Accordion("⚙️ 詳細設定（v5 CFG・Voice/Style Caption・バックエンド）", open=False):
                            os_apply_note = gr.Checkbox(
                                label="テキスト前処理を適用（伏せ字置換・記号除去）",
                                value=True,
                            )
                            with gr.Row():
                                os_seed = gr.Number(label="Seed", value=42, precision=0)
                                os_trunc = gr.Slider(
                                    label="Truncation Factor",
                                    minimum=0.5,
                                    maximum=1.0,
                                    step=0.01,
                                    value=0.85,
                                )
                                os_dur_scale = gr.Slider(
                                    label="話速 / 長さ倍率",
                                    minimum=0.7,
                                    maximum=1.4,
                                    step=0.05,
                                    value=1.0,
                                )
                                os_steps = gr.Number(
                                    label="Sampling Steps (0=モデル既定)", value=0, precision=0
                                )
                            with gr.Row():
                                os_cfg_text = gr.Slider(label="CFG Text", minimum=1.0, maximum=7.0, step=0.5, value=3.0)
                                os_cfg_cap = gr.Slider(label="CFG Style", minimum=1.0, maximum=12.0, step=0.5, value=5.0)
                                os_cfg_tag = gr.Slider(label="CFG Tag", minimum=1.0, maximum=12.0, step=0.5, value=5.0)
                                os_cfg_spk = gr.Slider(label="CFG Speaker", minimum=1.0, maximum=9.0, step=0.5, value=5.0)
                                os_cfg_voice = gr.Slider(label="CFG Voice", minimum=1.0, maximum=9.0, step=0.5, value=3.0)
                            os_cap_override = gr.Textbox(
                                label="Style Caption 手動上書き（話し方・感情。空欄ならスタイル／プリセット既定値）",
                                placeholder="例: 落ち着いた丁寧な話し方。一定のペースで明瞭に語る。",
                                lines=2,
                            )
                            os_voice_cap_override = gr.Textbox(
                                label="Voice Caption（参照音声なし時の Voice Design 用。参照音声あり時は自動スキップ）",
                                placeholder="例: 若い女性の声。明るく澄んだ、やや高めの声質。",
                                lines=2,
                            )

                        os_generate_btn = gr.Button("🔊 音声を生成", variant="primary", size="lg")

                    with gr.Column(scale=5):
                        os_out_audio = gr.Audio(label="生成音声プレイヤー（試聴）", type="filepath")
                        os_download = gr.File(label="ローカル保存用ダウンロード")
                        os_info = gr.Markdown("テキストを入力して「音声を生成」を押してください。")

                        with gr.Group():
                            gr.Markdown("#### 💾 現在のワンショット設定を「設定プリセット」として保存")
                            os_save_name = gr.Textbox(
                                label="設定プリセット名（オリジナルキャラ名など）",
                                placeholder="例: オリキャラ_桜（落ち着いたお姉さん）",
                            )
                            os_save_notes = gr.Textbox(
                                label="メモ（任意）",
                                placeholder="例: ベース声より少しゆっくり・優しめ",
                                lines=1,
                            )
                            os_save_setting_btn = gr.Button(
                                "💾 設定プリセットをDriveへ保存（同名は上書き）",
                                variant="secondary",
                            )
                            os_save_msg = gr.Markdown("")

            # ================================================================
            # TAB 2: NOVEL / SCRIPT BATCH STUDIO
            # ================================================================
            with gr.Tab("📖 小説・台本流し込み"):
                gr.Markdown(
                    "ローカルのAntigravityエージェントが作成した `script_job.json` を読み込むか、"
                    "下の欄へ小説本文を直接貼り付けて機械抽出＋手動微調整で一括音声化できます。"
                    "話者には **⭐ 設定プリセット** または **🎤 ベース音声プリセット** のどちらも適用できます。"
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
                                    label="既定話者（設定プリセット / ベース音声）",
                                    choices=_unified_choices(),
                                    value=_default_unified_ref(),
                                )
                                nb_narrator_speaker = gr.Dropdown(
                                    label="ナレーター話者（一般小説モード時）",
                                    choices=_unified_choices(),
                                    value=_default_unified_ref(),
                                )
                                nb_extract_btn = gr.Button("📝 本文から台本を抽出", variant="secondary")

                nb_status_md = gr.Markdown("台本を読み込むか、本文を抽出してください。")

                with gr.Accordion("🎭 話者への設定プリセット適用（キャラ声当て・詳細パラメータ反映）", open=True):
                    nb_speakers_summary_md = gr.Markdown(
                        _format_job_speakers_summary(None, preset_manager, spm)
                    )
                    with gr.Row():
                        nb_map_target_speaker = gr.Dropdown(
                            label="適用先の台本話者",
                            choices=[],
                            interactive=True,
                            scale=3,
                        )
                        nb_map_preset = gr.Dropdown(
                            label="適用する設定プリセット / ベース音声",
                            choices=_unified_choices(),
                            value=_default_unified_ref(),
                            interactive=True,
                            scale=5,
                        )
                        nb_apply_speaker_preset_btn = gr.Button(
                            "✨ この話者に設定を適用",
                            variant="secondary",
                            scale=2,
                        )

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

            # ================================================================
            # TAB 3: PRESETS, R18 DICTIONARIES, AND GPU / MODEL SETTINGS
            # ================================================================
            with gr.Tab("🎭 プリセット・辞書・環境設定"):
                with gr.Accordion(
                    "🎭 v5 設定プリセット管理（オリジナルキャラ設定・v4からのインポート）",
                    open=True,
                ):
                    gr.Markdown(
                        "v5専用フォルダ（`engines/v5/setting_presets/`）でキャラクター運用設定を管理します。"
                        "既存の v4 設定プリセットは変更せず、下のインポート欄から安全に複製・変換できます。"
                    )
                    with gr.Group():
                        gr.Markdown("#### 🔄 v4 設定プリセットから v5 へ複製インポート（元の v4 ファイルは変更しません）")
                        with gr.Row():
                            sp_v4_select = gr.Dropdown(
                                label="インポート元の v4 設定プリセット (Drive/setting_presets/)",
                                choices=_legacy_v4_choices(),
                                value=_legacy_v4_choices()[0][1] if _legacy_v4_choices() else None,
                                interactive=True,
                                scale=5,
                            )
                            sp_v4_import_one_btn = gr.Button("📥 選択をv5へ取込", variant="secondary", scale=2)
                            sp_v4_import_all_btn = gr.Button("📦 v4全件を一括取込", variant="secondary", scale=2)
                        sp_v4_import_msg = gr.Markdown("")

                    with gr.Row():
                        sp_select = gr.Dropdown(
                            label="編集する v5 設定プリセット",
                            choices=_sp_manage_choices(),
                            value=_default_sp_manage_id(),
                            interactive=True,
                            scale=5,
                        )
                        sp_reload_btn = gr.Button("🔄 Drive再読込", scale=1)

                    with gr.Row():
                        with gr.Column(scale=6):
                            sp_display_name = gr.Textbox(
                                label="設定プリセット名（オリジナルキャラ名）",
                                placeholder="例: オリキャラ_桜",
                            )
                            with gr.Row():
                                sp_voice_preset = gr.Dropdown(
                                    label="ベース音声プリセット（声質ソース・空欄でVoice Design）",
                                    choices=_sp_voice_choices(),
                                    value=_default_preset_id() or "",
                                    interactive=True,
                                    scale=4,
                                )
                                sp_copy_base_btn = gr.Button("📋 ベース既定値を取り込む", scale=2)
                            sp_preview = gr.Audio(
                                label="選択中ベース音声の参照サンプル試聴",
                                value=(
                                    str(preset_manager.get_preview_clip(_default_preset_id()))
                                    if _default_preset_id()
                                    and preset_manager.get_preview_clip(_default_preset_id())
                                    else None
                                ),
                                type="filepath",
                                interactive=False,
                            )
                            sp_voice_cap = gr.Textbox(
                                label="Voice Caption（参照音声なし時の Voice Design 用）",
                                placeholder="例: 若い女性の声。明るく澄んだ声質。",
                                lines=2,
                            )
                            sp_normal_cap = gr.Textbox(label="通常 Style Caption", lines=2)
                            sp_moan_cap = gr.Textbox(label="喘ぎ専用 Style Caption", lines=2)
                            sp_cap_override = gr.Textbox(
                                label="ワンショット用 Style Caption 手動上書き（空欄なら通常/喘ぎを使用）",
                                lines=2,
                            )
                            sp_notes = gr.Textbox(label="メモ（キャラ特徴・調整メモ）", lines=2)

                        with gr.Column(scale=6):
                            gr.Markdown("#### ⚙️ 詳細設定パラメータ（ワンショット・台本バッチ共通）")
                            with gr.Row():
                                sp_style = gr.Dropdown(
                                    label="ワンショット既定演出スタイル",
                                    choices=_style_choices(),
                                    value=_style_choices()[0],
                                )
                                sp_apply_note = gr.Checkbox(
                                    label="テキスト前処理を適用（ワンショット時）",
                                    value=True,
                                )
                            with gr.Row():
                                sp_seed = gr.Number(label="Seed", value=42, precision=0)
                                sp_trunc = gr.Slider(
                                    label="Truncation Factor",
                                    minimum=0.5,
                                    maximum=1.0,
                                    step=0.01,
                                    value=0.85,
                                )
                                sp_dur_scale = gr.Slider(
                                    label="話速 / 長さ倍率",
                                    minimum=0.7,
                                    maximum=1.4,
                                    step=0.05,
                                    value=1.0,
                                )
                                sp_steps = gr.Number(
                                    label="Sampling Steps (0=モデル既定)", value=0, precision=0
                                )
                            with gr.Row():
                                sp_cfg_text = gr.Slider(
                                    label="CFG Text", minimum=1.0, maximum=7.0, step=0.5, value=3.0
                                )
                                sp_cfg_cap = gr.Slider(
                                    label="CFG Style", minimum=1.0, maximum=12.0, step=0.5, value=5.0
                                )
                                sp_cfg_tag = gr.Slider(
                                    label="CFG Tag", minimum=1.0, maximum=12.0, step=0.5, value=5.0
                                )
                                sp_cfg_spk = gr.Slider(
                                    label="CFG Speaker", minimum=1.0, maximum=9.0, step=0.5, value=5.0
                                )
                                sp_cfg_voice = gr.Slider(
                                    label="CFG Voice", minimum=1.0, maximum=9.0, step=0.5, value=3.0
                                )
                            with gr.Row():
                                sp_save_btn = gr.Button("💾 v5設定プリセットをDriveへ保存", variant="primary")
                                sp_clone_btn = gr.Button("➕ 別名で新規保存", variant="secondary")
                                sp_delete_btn = gr.Button("🗑️ 削除", variant="stop")
                            sp_msg = gr.Markdown("")

                with gr.Accordion(
                    "🎤 ベース音声プリセット管理（参照音声素材・テンプレート既定値）",
                    open=False,
                ):
                    gr.Markdown(
                        "声質の元となる参照音声（WAV/潜在キャッシュ）と、設定プリセット作成時のベース（テンプレート）既定値を管理します。"
                    )
                    with gr.Row():
                        with gr.Column(scale=6):
                            pm_select = gr.Dropdown(
                                label="編集するベース音声プリセット",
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
                            pm_normal_cap = gr.Textbox(label="ベース通常キャプション", lines=2)
                            pm_moan_cap = gr.Textbox(label="ベース喘ぎ専用キャプション", lines=2)
                            with gr.Row():
                                pm_seed = gr.Number(label="既定Seed", value=42, precision=0)
                                pm_trunc = gr.Slider(
                                    label="既定Truncation",
                                    minimum=0.5,
                                    maximum=1.0,
                                    step=0.01,
                                    value=0.85,
                                )
                                pm_dur_scale = gr.Slider(
                                    label="既定話速倍率",
                                    minimum=0.7,
                                    maximum=1.4,
                                    step=0.05,
                                    value=1.0,
                                )
                            with gr.Row():
                                pm_steps = gr.Number(
                                    label="既定Steps (0=モデル既定)", value=0, precision=0
                                )
                                pm_cfg_text = gr.Slider(
                                    label="既定CFG Text", minimum=1.0, maximum=7.0, step=0.5, value=3.0
                                )
                                pm_cfg_cap = gr.Slider(
                                    label="既定CFG Caption", minimum=1.0, maximum=12.0, step=0.5, value=3.0
                                )
                                pm_cfg_spk = gr.Slider(
                                    label="既定CFG Speaker", minimum=1.0, maximum=9.0, step=0.5, value=5.0
                                )
                            with gr.Row():
                                pm_save_btn = gr.Button("💾 ベース設定をDriveへ保存", variant="primary")
                                pm_create_setting_btn = gr.Button(
                                    "✨ このベースから設定プリセットを作成", variant="secondary"
                                )
                            pm_msg = gr.Markdown("")

                        with gr.Column(scale=6):
                            gr.Markdown("#### 新規ベース音声プリセットを追加")
                            new_game = gr.Textbox(label="作品名 / カテゴリ", value="Custom")
                            new_speaker = gr.Textbox(label="話者名", placeholder="例: ヒロインA")
                            new_files = gr.File(
                                label="参照音声ファイル（複数短クリップ計30〜90秒推奨）",
                                file_count="multiple",
                                type="filepath",
                            )
                            new_add_btn = gr.Button("➕ ベース音声プリセットを追加登録")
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
                        env_warmup_btn = gr.Button("⚡ 全ベース音声の潜在 (.pt) を一括事前計算")
                    env_action_msg = gr.Markdown("")

        # ================================================================
        # EVENT HANDLERS — TAB 1 (ONE-SHOT & SETTING PRESET SAVE/RESTORE)
        # ================================================================
        def _on_os_preset_change(pid: str | None) -> str | None:
            if not pid:
                return None
            clip = preset_manager.get_preview_clip(pid)
            return str(clip) if clip else None

        os_preset.change(_on_os_preset_change, inputs=[os_preset], outputs=[os_preview_audio])

        def _on_os_apply_style_params(style_name: str):
            styles = _get_dicts().caption_presets.get("oneshot_style_presets", {})
            style_cfg = styles.get(style_name, {}) if isinstance(styles, dict) else {}
            rec = style_cfg.get("recommended_params") if isinstance(style_cfg, dict) else None
            if not isinstance(rec, dict) or not rec:
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    f"ℹ️ スタイル **`{style_name}`** には個別の推奨パラメータ定義がありません（現在の詳細設定を維持します）。",
                )
            apply_note = bool(rec.get("apply_note_transforms", True))
            trunc = float(rec.get("truncation_factor", 0.85))
            dur = float(rec.get("duration_scale", 1.0))
            cfg_t = float(rec.get("cfg_scale_text", 3.0))
            cfg_st = float(rec.get("cfg_scale_style", rec.get("cfg_scale_caption", 5.0)))
            cfg_tag = float(rec.get("cfg_scale_tag", 5.0))
            cfg_s = float(rec.get("cfg_scale_speaker", 5.0))
            cfg_v = float(rec.get("cfg_scale_voice", 3.0))
            cap_note = ""
            style_cap = str(style_cfg.get("caption_override", "")).strip()
            if style_cap:
                cap_note = f"\n- スタイル標準 Style Caption（手動上書きが空欄時に自動適用）: {style_cap}"
            summary = (
                f"✨ スタイル **`{style_name}`** の推奨パラメータを反映しました："
                f"`Trunc={trunc:.2f}` / `話速=x{dur:.2f}` / "
                f"`CFG(T:{cfg_t:.1f}/St:{cfg_st:.1f}/Tag:{cfg_tag:.1f}/Sp:{cfg_s:.1f})`"
                f"{cap_note}"
            )
            return apply_note, trunc, dur, cfg_t, cfg_st, cfg_tag, cfg_s, cfg_v, summary

        os_apply_style_params_btn.click(
            _on_os_apply_style_params,
            inputs=[os_style],
            outputs=[
                os_apply_note,
                os_trunc,
                os_dur_scale,
                os_cfg_text,
                os_cfg_cap,
                os_cfg_tag,
                os_cfg_spk,
                os_cfg_voice,
                os_setting_summary,
            ],
        )

        def _on_os_load_base_defaults(pid: str | None):
            styles = _style_choices()
            default_style = styles[0] if styles else "通常"
            if not pid:
                return (
                    "",
                    _setting_summary_md(None),
                    default_style,
                    True,
                    42,
                    0.85,
                    1.0,
                    0,
                    3.0,
                    5.0,
                    5.0,
                    5.0,
                    3.0,
                    "",
                    "",
                )
            p = preset_manager.get_preset(pid)
            summary = (
                f"📋 ベース音声 **`{p.display_name}`** の既定テンプレート値を読み込みました。"
                f"（話速 `x{p.duration_scale:.2f}` / Seed `{p.default_seed}` / Trunc `{p.truncation_factor:.2f}`）"
            )
            return (
                "",
                summary,
                default_style,
                True,
                p.default_seed,
                p.truncation_factor,
                p.duration_scale,
                p.num_steps,
                p.cfg_scale_text,
                5.0,
                5.0,
                p.cfg_scale_speaker,
                3.0,
                "",
                "",
            )

        os_load_base_btn.click(
            _on_os_load_base_defaults,
            inputs=[os_preset],
            outputs=[
                os_setting_preset,
                os_setting_summary,
                os_style,
                os_apply_note,
                os_seed,
                os_trunc,
                os_dur_scale,
                os_steps,
                os_cfg_text,
                os_cfg_cap,
                os_cfg_tag,
                os_cfg_spk,
                os_cfg_voice,
                os_cap_override,
                os_voice_cap_override,
            ],
        )

        def _on_os_setting_preset_change(setting_id: str | None):
            if not setting_id:
                return (gr.update(),) * 17 + (_setting_summary_md(None),)
            sp = spm.resolve_preset(setting_id)
            if sp is None:
                return (gr.update(),) * 17 + (f"⚠️ 設定プリセット `{setting_id}` が見つかりません。",)

            valid_voice_ids = {v for _, v in _preset_choices()}
            voice_val = (
                sp.voice_preset_id
                if (sp.voice_preset_id and sp.voice_preset_id in valid_voice_ids)
                else ""
            )
            preview = (
                str(preset_manager.get_preview_clip(voice_val))
                if (voice_val and preset_manager.get_preview_clip(voice_val))
                else None
            )
            styles = _style_choices()
            style_val = sp.style_name if sp.style_name in styles else styles[0]
            return (
                voice_val,
                preview,
                style_val,
                sp.apply_note_transforms,
                sp.seed,
                sp.truncation_factor,
                sp.duration_scale,
                sp.num_steps,
                sp.cfg_scale_text,
                sp.cfg_scale_style,
                sp.cfg_scale_tag,
                sp.cfg_scale_speaker,
                sp.cfg_scale_voice,
                sp.caption_override,
                sp.voice_caption,
                sp.display_name,
                sp.notes,
                _setting_summary_md(sp),
            )

        os_setting_preset.change(
            _on_os_setting_preset_change,
            inputs=[os_setting_preset],
            outputs=[
                os_preset,
                os_preview_audio,
                os_style,
                os_apply_note,
                os_seed,
                os_trunc,
                os_dur_scale,
                os_steps,
                os_cfg_text,
                os_cfg_cap,
                os_cfg_tag,
                os_cfg_spk,
                os_cfg_voice,
                os_cap_override,
                os_voice_cap_override,
                os_save_name,
                os_save_notes,
                os_setting_summary,
            ],
        )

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
            cfg_st: float,
            cfg_tag: float,
            cfg_s: float,
            cfg_v: float,
            cap_over: str,
            voice_cap_over: str = "",
            setting_id: str | None = None,
        ):
            try:
                res = run_oneshot(
                    text=text,
                    preset_id=pid or None,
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
                    cfg_scale_style=float(cfg_st),
                    cfg_scale_tag=float(cfg_tag),
                    cfg_scale_speaker=float(cfg_s),
                    cfg_scale_voice=float(cfg_v),
                    style_caption_override=cap_over or "",
                    voice_caption_override=voice_cap_over or "",
                    setting_preset_id=setting_id or None,
                    setting_preset_manager=spm,
                )
                warn_txt = (
                    "\n- ⚠️ " + "\n- ⚠️ ".join(res.warnings) if res.warnings else ""
                )
                voice_line = (
                    f"\n- **Voice Caption**: {res.effective_voice_caption}"
                    if res.effective_voice_caption
                    else ""
                )
                info = (
                    f"### ✅ 生成完了（{res.duration_sec:.2f}秒 / 処理 {res.elapsed_sec:.2f}秒）\n"
                    f"- **合成テキスト**: `{res.synthesis_text}`\n"
                    f"- **Style Caption**: {res.effective_style_caption or '(なし)'}"
                    f"{voice_line}\n"
                    f"- **Seed**: `{res.used_seed}` ｜ **話速**: `x{float(dur_scale):.2f}`\n"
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
                os_cfg_tag,
                os_cfg_spk,
                os_cfg_voice,
                os_cap_override,
                os_voice_cap_override,
                os_setting_preset,
            ],
            outputs=[os_out_audio, os_download, os_info],
        )

        def _on_os_save_setting_preset(
            save_name: str,
            save_notes: str,
            voice_pid: str | None,
            style: str,
            apply_note: bool,
            seed: float,
            trunc: float,
            dur_scale: float,
            steps: float,
            cfg_t: float,
            cfg_st: float,
            cfg_tag: float,
            cfg_s: float,
            cfg_v: float,
            cap_over: str,
            voice_cap_over: str,
            active_setting_id: str | None,
        ):
            try:
                clean_name = (save_name or "").strip()
                if not clean_name:
                    raise ValueError("設定プリセット名を入力してください。")

                existing = spm.find_by_display_name(clean_name)
                active_sp = spm.resolve_preset(active_setting_id) if active_setting_id else None
                if existing is None and active_sp is not None and active_sp.display_name.strip() == clean_name:
                    existing = active_sp

                caption_source = existing
                if (
                    caption_source is None
                    and active_sp is not None
                    and active_sp.voice_preset_id == (voice_pid or None)
                ):
                    caption_source = active_sp

                base_voice = preset_manager.resolve_speaker(voice_pid) if voice_pid else None
                normal_cap = (
                    caption_source.normal_caption
                    if caption_source is not None
                    else (base_voice.normal_caption if base_voice is not None else DEFAULT_NORMAL_CAPTION)
                )
                moaning_cap = (
                    caption_source.moaning_caption
                    if caption_source is not None
                    else (base_voice.moaning_caption if base_voice is not None else DEFAULT_MOANING_CAPTION)
                )

                style_presets = _get_dicts().caption_presets.get("oneshot_style_presets", {})
                style_cfg = style_presets.get(style, {}) if isinstance(style_presets, dict) else {}
                mode = str(style_cfg.get("mode", "normal"))
                style_has_own_caption = bool(str(style_cfg.get("caption_override", "")).strip())
                clean_override = (cap_over or "").strip()
                if clean_override:
                    if mode in ("moaning", "oho"):
                        moaning_cap = clean_override
                    elif not style_has_own_caption:
                        normal_cap = clean_override

                saved, created = spm.upsert_preset(
                    display_name=clean_name,
                    voice_preset_id=voice_pid or None,
                    style_name=style,
                    apply_note_transforms=bool(apply_note),
                    voice_caption=(voice_cap_over or "").strip(),
                    normal_caption=normal_cap,
                    moaning_caption=moaning_cap,
                    caption_override=clean_override,
                    seed=int(seed),
                    truncation_factor=float(trunc),
                    duration_scale=float(dur_scale),
                    num_steps=max(0, int(steps or 0)),
                    cfg_scale_text=float(cfg_t),
                    cfg_scale_caption=float(cfg_st),
                    cfg_scale_voice=float(cfg_v),
                    cfg_scale_style=float(cfg_st),
                    cfg_scale_tag=float(cfg_tag),
                    cfg_scale_speaker=float(cfg_s),
                    notes=(save_notes or "").strip(),
                    setting_id=existing.setting_id if existing is not None else None,
                    overwrite_same_name=True,
                    voice_preset_manager=preset_manager,
                )
                action_label = "新規保存" if created else "上書き保存"
                os_choices = _os_setting_choices()
                sp_choices = _sp_manage_choices()
                uni_choices = _unified_choices()
                return (
                    _header_md(),
                    f"✅ v5設定プリセット **`{saved.display_name}`** を{action_label}しました（`engines/v5/setting_presets/{saved.setting_id}.json`）。",
                    gr.update(choices=os_choices, value=saved.setting_id),
                    _setting_summary_md(saved),
                    gr.update(choices=uni_choices),
                    gr.update(choices=uni_choices),
                    gr.update(choices=uni_choices),
                    gr.update(choices=sp_choices),
                )
            except Exception as exc:
                return (
                    gr.update(),
                    f"❌ 保存エラー: {exc}",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )

        os_save_setting_btn.click(
            _on_os_save_setting_preset,
            inputs=[
                os_save_name,
                os_save_notes,
                os_preset,
                os_style,
                os_apply_note,
                os_seed,
                os_trunc,
                os_dur_scale,
                os_steps,
                os_cfg_text,
                os_cfg_cap,
                os_cfg_tag,
                os_cfg_spk,
                os_cfg_voice,
                os_cap_override,
                os_voice_cap_override,
                os_setting_preset,
            ],
            outputs=[
                header_md,
                os_save_msg,
                os_setting_preset,
                os_setting_summary,
                nb_default_speaker,
                nb_narrator_speaker,
                nb_map_preset,
                sp_select,
            ],
        )

        # ================================================================
        # EVENT HANDLERS — TAB 2 (NOVEL / SCRIPT BATCH STUDIO)
        # ================================================================
        def _speaker_dropdown_update(job: ScriptJob | None):
            names = _job_speaker_names(job)
            return gr.update(choices=names, value=names[0] if names else None)

        def _load_job_object(job: ScriptJob):
            state_holder["job"] = job
            state_holder["records"] = []
            ver = run_structural_verification(job)
            return (
                job.project_name,
                _job_to_table_rows(job),
                ver.to_markdown(),
                _speaker_dropdown_update(job),
                _format_job_speakers_summary(job, preset_manager, spm),
            )

        def _on_upload_json(file_path: str | None):
            if not file_path:
                return (
                    gr.update(),
                    gr.update(),
                    "JSONファイルを選択してください。",
                    gr.update(),
                    gr.update(),
                )
            try:
                job = ScriptJob.load_json(file_path)
                return _load_job_object(job)
            except Exception as exc:
                return (
                    gr.update(),
                    gr.update(),
                    f"❌ JSON読込エラー: {exc}",
                    gr.update(),
                    gr.update(),
                )

        def _on_load_drive_json(filename: str | None):
            if not filename:
                return (
                    gr.update(),
                    gr.update(),
                    "Driveのプロジェクトを選択してください。",
                    gr.update(),
                    gr.update(),
                )
            path = layout.projects / filename
            return _on_upload_json(str(path))

        nb_json_upload.change(
            _on_upload_json,
            inputs=[nb_json_upload],
            outputs=[
                nb_project_name,
                nb_table,
                nb_status_md,
                nb_map_target_speaker,
                nb_speakers_summary_md,
            ],
        )
        nb_load_drive_btn.click(
            _on_load_drive_json,
            inputs=[nb_drive_json],
            outputs=[
                nb_project_name,
                nb_table,
                nb_status_md,
                nb_map_target_speaker,
                nb_speakers_summary_md,
            ],
        )

        def _on_extract_novel(
            novel_text: str,
            project_name: str,
            mode: str,
            default_ref: str | None,
            narrator_ref: str | None,
        ):
            if not novel_text.strip():
                return (
                    [],
                    "⚠️ 小説本文を入力してください。",
                    gr.update(choices=[], value=None),
                    _format_job_speakers_summary(None, preset_manager, spm),
                )
            dicts = _get_dicts()
            speakers = _speakers_from_presets(preset_manager, spm)

            def_resolved = resolve_unified_speaker_ref(default_ref, preset_manager, spm)
            nar_resolved = resolve_unified_speaker_ref(narrator_ref, preset_manager, spm)
            default_sp = ""
            if def_resolved is not None:
                default_sp, def_spec = def_resolved
                speakers[default_sp] = def_spec
            narrator_sp = default_sp
            if nar_resolved is not None:
                narrator_sp, nar_spec = nar_resolved
                speakers[narrator_sp] = nar_spec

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
            return (
                _job_to_table_rows(job),
                ver.to_markdown(),
                _speaker_dropdown_update(job),
                _format_job_speakers_summary(job, preset_manager, spm),
            )

        nb_extract_btn.click(
            _on_extract_novel,
            inputs=[nb_novel_text, nb_project_name, nb_mode, nb_default_speaker, nb_narrator_speaker],
            outputs=[nb_table, nb_status_md, nb_map_target_speaker, nb_speakers_summary_md],
        )

        def _on_apply_speaker_preset(target_speaker: str | None, preset_ref: str | None):
            job: ScriptJob | None = state_holder.get("job")
            if job is None:
                return (
                    gr.update(),
                    "⚠️ 先に台本を読み込むか本文を抽出してください。",
                    _format_job_speakers_summary(None, preset_manager, spm),
                )
            if not target_speaker or not target_speaker.strip():
                return (
                    gr.update(),
                    "⚠️ 適用先の台本話者を選択してください。",
                    _format_job_speakers_summary(job, preset_manager, spm),
                )
            resolved = resolve_unified_speaker_ref(
                preset_ref,
                preset_manager,
                spm,
                speaker_name=target_speaker.strip(),
            )
            if resolved is None:
                return (
                    gr.update(),
                    "⚠️ 適用する設定プリセット／ベース音声を選択してください。",
                    _format_job_speakers_summary(job, preset_manager, spm),
                )
            _, new_spec = resolved
            job.speakers[target_speaker.strip()] = new_spec

            # Recompute caption_registry preserving current moaning/exception flags
            dicts = _get_dicts()
            cond1_ids = [s.span_id for s in job.spans if s.is_moaning and s.kind in ("line", "thought")]
            exc_ids = [
                s.span_id
                for s in job.spans
                if (not s.is_moaning) and s.kind in ("line", "thought")
            ]
            apply_moaning_rules(
                job,
                cond1_span_ids=cond1_ids,
                moaning_lexicon=dicts.moaning_lexicon,
                exception_span_ids=exc_ids,
                replacement_table=dicts.replacement_table,
                ignore_symbols=dicts.ignore_symbols,
                dry_run=False,
                allow_unresolved_speakers=True,
            )
            state_holder["job"] = job
            ver = run_structural_verification(job)
            status = f"✅ 話者 **`{target_speaker.strip()}`** に設定を適用しました。\n\n" + ver.to_markdown()
            return (
                _job_to_table_rows(job),
                status,
                _format_job_speakers_summary(job, preset_manager, spm),
            )

        nb_apply_speaker_preset_btn.click(
            _on_apply_speaker_preset,
            inputs=[nb_map_target_speaker, nb_map_preset],
            outputs=[nb_table, nb_status_md, nb_speakers_summary_md],
        )

        def _on_sync_table(table_data: Any):
            job: ScriptJob | None = state_holder.get("job")
            if job is None:
                return (
                    gr.update(),
                    "先に台本を読み込むか本文を抽出してください。",
                    gr.update(),
                    gr.update(),
                )
            job, summary = _sync_table_into_job(
                job, table_data, _get_dicts(), preset_manager, spm
            )
            state_holder["job"] = job
            return (
                _job_to_table_rows(job),
                summary,
                _speaker_dropdown_update(job),
                _format_job_speakers_summary(job, preset_manager, spm),
            )

        nb_sync_btn.click(
            _on_sync_table,
            inputs=[nb_table],
            outputs=[nb_table, nb_status_md, nb_map_target_speaker, nb_speakers_summary_md],
        )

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
            job, _ = _sync_table_into_job(job, table_data, _get_dicts(), preset_manager, spm)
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
                    setting_preset_manager=spm,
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
                setting_preset_manager=spm,
            )
            return rep.to_markdown()

        nb_verify_btn.click(_on_verify_content, outputs=[nb_verify_md])

        # ================================================================
        # EVENT HANDLERS — TAB 3 (SETTING PRESETS, VOICE PRESETS, DICTS, ENV)
        # ================================================================
        def _load_setting_preset_fields(setting_id: str | None):
            styles = _style_choices()
            default_style = styles[0] if styles else "通常"
            if not setting_id:
                base_id = _default_preset_id() or ""
                base_p = preset_manager.resolve_speaker(base_id) if base_id else None
                clip = preset_manager.get_preview_clip(base_id) if base_id else None
                return (
                    "",
                    base_id,
                    str(clip) if clip else None,
                    "",
                    base_p.normal_caption if base_p else DEFAULT_NORMAL_CAPTION,
                    base_p.moaning_caption if base_p else DEFAULT_MOANING_CAPTION,
                    "",
                    "",
                    default_style,
                    True,
                    base_p.default_seed if base_p else 42,
                    base_p.truncation_factor if base_p else 0.85,
                    base_p.duration_scale if base_p else 1.0,
                    base_p.num_steps if base_p else 0,
                    base_p.cfg_scale_text if base_p else 3.0,
                    5.0,
                    5.0,
                    base_p.cfg_scale_speaker if base_p else 5.0,
                    3.0,
                )
            sp = spm.resolve_preset(setting_id)
            if sp is None:
                return (gr.update(),) * 19
            valid_voice_ids = {v for _, v in _preset_choices()}
            voice_val = (
                sp.voice_preset_id
                if (sp.voice_preset_id and sp.voice_preset_id in valid_voice_ids)
                else ""
            )
            clip = preset_manager.get_preview_clip(voice_val) if voice_val else None
            style_val = sp.style_name if sp.style_name in styles else default_style
            return (
                sp.display_name,
                voice_val,
                str(clip) if clip else None,
                sp.voice_caption,
                sp.normal_caption,
                sp.moaning_caption,
                sp.caption_override,
                sp.notes,
                style_val,
                sp.apply_note_transforms,
                sp.seed,
                sp.truncation_factor,
                sp.duration_scale,
                sp.num_steps,
                sp.cfg_scale_text,
                sp.cfg_scale_style,
                sp.cfg_scale_tag,
                sp.cfg_scale_speaker,
                sp.cfg_scale_voice,
            )

        sp_select.change(
            _load_setting_preset_fields,
            inputs=[sp_select],
            outputs=[
                sp_display_name,
                sp_voice_preset,
                sp_preview,
                sp_voice_cap,
                sp_normal_cap,
                sp_moan_cap,
                sp_cap_override,
                sp_notes,
                sp_style,
                sp_apply_note,
                sp_seed,
                sp_trunc,
                sp_dur_scale,
                sp_steps,
                sp_cfg_text,
                sp_cfg_cap,
                sp_cfg_tag,
                sp_cfg_spk,
                sp_cfg_voice,
            ],
        )

        sp_voice_preset.change(
            _on_os_preset_change,
            inputs=[sp_voice_preset],
            outputs=[sp_preview],
        )

        def _on_sp_copy_base_defaults(voice_pid: str | None):
            if not voice_pid:
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    "⚠️ ベース音声プリセットを選択してください。",
                )
            vp = preset_manager.resolve_speaker(voice_pid)
            if vp is None:
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    f"⚠️ ベース音声 `{voice_pid}` が見つかりません。",
                )
            return (
                vp.normal_caption,
                vp.moaning_caption,
                vp.default_seed,
                vp.truncation_factor,
                vp.duration_scale,
                vp.num_steps,
                vp.cfg_scale_text,
                vp.cfg_scale_caption,
                vp.cfg_scale_speaker,
                f"📋 ベース音声 **`{vp.display_name}`** のテンプレート既定値を取り込みました。",
            )

        sp_copy_base_btn.click(
            _on_sp_copy_base_defaults,
            inputs=[sp_voice_preset],
            outputs=[
                sp_normal_cap,
                sp_moan_cap,
                sp_seed,
                sp_trunc,
                sp_dur_scale,
                sp_steps,
                sp_cfg_text,
                sp_cfg_cap,
                sp_cfg_spk,
                sp_msg,
            ],
        )

        def _save_sp_impl(
            selected_id: str | None,
            display_name: str,
            voice_pid: str | None,
            voice_cap: str,
            normal_cap: str,
            moan_cap: str,
            cap_over: str,
            notes: str,
            style: str,
            apply_note: bool,
            seed: float,
            trunc: float,
            dur_scale: float,
            steps: float,
            cfg_t: float,
            cfg_st: float,
            cfg_tag: float,
            cfg_s: float,
            cfg_v: float,
            *,
            force_new: bool,
        ):
            try:
                saved, created = spm.upsert_preset(
                    display_name=display_name,
                    voice_preset_id=voice_pid or None,
                    style_name=style,
                    apply_note_transforms=bool(apply_note),
                    voice_caption=voice_cap or "",
                    normal_caption=normal_cap,
                    moaning_caption=moan_cap,
                    caption_override=cap_over or "",
                    seed=int(seed),
                    truncation_factor=float(trunc),
                    duration_scale=float(dur_scale),
                    num_steps=max(0, int(steps or 0)),
                    cfg_scale_text=float(cfg_t),
                    cfg_scale_caption=float(cfg_st),
                    cfg_scale_voice=float(cfg_v),
                    cfg_scale_style=float(cfg_st),
                    cfg_scale_tag=float(cfg_tag),
                    cfg_scale_speaker=float(cfg_s),
                    notes=notes or "",
                    setting_id=None if force_new else (selected_id or None),
                    overwrite_same_name=not force_new,
                    voice_preset_manager=preset_manager,
                )
                label = "新規作成" if created else "上書き保存"
                sp_choices = _sp_manage_choices()
                os_choices = _os_setting_choices()
                uni_choices = _unified_choices()
                return (
                    _header_md(),
                    f"✅ v5設定プリセット **`{saved.display_name}`** を{label}しました（`engines/v5/setting_presets/{saved.setting_id}.json`）。",
                    gr.update(choices=sp_choices, value=saved.setting_id),
                    gr.update(choices=os_choices),
                    gr.update(choices=uni_choices),
                    gr.update(choices=uni_choices),
                    gr.update(choices=uni_choices),
                )
            except Exception as exc:
                return (
                    gr.update(),
                    f"❌ 保存エラー: {exc}",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )

        def _on_sp_save(
            selected_id: str | None,
            display_name: str,
            voice_pid: str | None,
            voice_cap: str,
            normal_cap: str,
            moan_cap: str,
            cap_over: str,
            notes: str,
            style: str,
            apply_note: bool,
            seed: float,
            trunc: float,
            dur_scale: float,
            steps: float,
            cfg_t: float,
            cfg_st: float,
            cfg_tag: float,
            cfg_s: float,
            cfg_v: float,
        ):
            return _save_sp_impl(
                selected_id,
                display_name,
                voice_pid,
                voice_cap,
                normal_cap,
                moan_cap,
                cap_over,
                notes,
                style,
                apply_note,
                seed,
                trunc,
                dur_scale,
                steps,
                cfg_t,
                cfg_st,
                cfg_tag,
                cfg_s,
                cfg_v,
                force_new=False,
            )

        def _on_sp_clone(
            selected_id: str | None,
            display_name: str,
            voice_pid: str | None,
            voice_cap: str,
            normal_cap: str,
            moan_cap: str,
            cap_over: str,
            notes: str,
            style: str,
            apply_note: bool,
            seed: float,
            trunc: float,
            dur_scale: float,
            steps: float,
            cfg_t: float,
            cfg_st: float,
            cfg_tag: float,
            cfg_s: float,
            cfg_v: float,
        ):
            return _save_sp_impl(
                selected_id,
                display_name,
                voice_pid,
                voice_cap,
                normal_cap,
                moan_cap,
                cap_over,
                notes,
                style,
                apply_note,
                seed,
                trunc,
                dur_scale,
                steps,
                cfg_t,
                cfg_st,
                cfg_tag,
                cfg_s,
                cfg_v,
                force_new=True,
            )

        sp_form_inputs = [
            sp_select,
            sp_display_name,
            sp_voice_preset,
            sp_voice_cap,
            sp_normal_cap,
            sp_moan_cap,
            sp_cap_override,
            sp_notes,
            sp_style,
            sp_apply_note,
            sp_seed,
            sp_trunc,
            sp_dur_scale,
            sp_steps,
            sp_cfg_text,
            sp_cfg_cap,
            sp_cfg_tag,
            sp_cfg_spk,
            sp_cfg_voice,
        ]
        sp_sync_outputs = [
            header_md,
            sp_msg,
            sp_select,
            os_setting_preset,
            nb_default_speaker,
            nb_narrator_speaker,
            nb_map_preset,
        ]

        sp_save_btn.click(_on_sp_save, inputs=sp_form_inputs, outputs=sp_sync_outputs)
        sp_clone_btn.click(_on_sp_clone, inputs=sp_form_inputs, outputs=sp_sync_outputs)

        def _on_import_v4_one(legacy_id: str | None):
            if not legacy_id:
                return (
                    gr.update(),
                    "⚠️ インポート元の v4 設定プリセットを選択してください。",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            legacy_list = SettingPresetManager.list_legacy_presets(layout.legacy_v4_setting_presets)
            target = next((p for p in legacy_list if p.setting_id == legacy_id), None)
            if target is None:
                return (
                    gr.update(),
                    f"⚠️ v4 設定プリセット `{legacy_id}` が見つかりません。",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            saved, created = spm.import_from_legacy(target, overwrite_same_name=False)
            sp_choices = _sp_manage_choices()
            os_choices = _os_setting_choices()
            uni_choices = _unified_choices()
            return (
                _header_md(),
                f"✅ v4 プリセット **`{target.display_name}`** を v5 用へ取り込みました（`{saved.setting_id}.json`）。",
                gr.update(choices=sp_choices, value=saved.setting_id),
                gr.update(choices=os_choices),
                gr.update(choices=uni_choices),
                gr.update(choices=uni_choices),
                gr.update(choices=uni_choices),
            )

        def _on_import_v4_all():
            imported, skipped = spm.import_all_from_legacy(
                layout.legacy_v4_setting_presets, overwrite_same_name=False
            )
            sp_choices = _sp_manage_choices()
            os_choices = _os_setting_choices()
            uni_choices = _unified_choices()
            if not imported and not skipped:
                msg = "ℹ️ `Drive/setting_presets/` にインポート可能な v4 設定プリセットはありません。"
            else:
                msg = (
                    f"✅ v4 一括取込完了：新規取り込み **{len(imported)}件** / 同名スキップ **{len(skipped)}件**"
                )
            next_val = imported[0].setting_id if imported else _default_sp_manage_id()
            return (
                _header_md(),
                msg,
                gr.update(choices=sp_choices, value=next_val),
                gr.update(choices=os_choices),
                gr.update(choices=uni_choices),
                gr.update(choices=uni_choices),
                gr.update(choices=uni_choices),
            )

        v4_import_outputs = [
            header_md,
            sp_v4_import_msg,
            sp_select,
            os_setting_preset,
            nb_default_speaker,
            nb_narrator_speaker,
            nb_map_preset,
        ]
        sp_v4_import_one_btn.click(
            _on_import_v4_one, inputs=[sp_v4_select], outputs=v4_import_outputs
        )
        sp_v4_import_all_btn.click(_on_import_v4_all, outputs=v4_import_outputs)

        def _on_sp_delete(selected_id: str | None):
            if not selected_id:
                return (
                    gr.update(),
                    "⚠️ 削除する設定プリセットを選択してください。",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            deleted = spm.delete_preset(selected_id)
            if not deleted:
                return (
                    gr.update(),
                    f"⚠️ 設定プリセット `{selected_id}` は存在しません。",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            sp_choices = _sp_manage_choices()
            os_choices = _os_setting_choices()
            uni_choices = _unified_choices()
            next_sp = _default_sp_manage_id()
            return (
                _header_md(),
                f"🗑️ 設定プリセット `{selected_id}` を削除しました。",
                gr.update(choices=sp_choices, value=next_sp),
                gr.update(choices=os_choices, value=""),
                gr.update(choices=uni_choices),
                gr.update(choices=uni_choices),
                gr.update(choices=uni_choices),
            )

        sp_delete_btn.click(_on_sp_delete, inputs=[sp_select], outputs=sp_sync_outputs)

        # Base Voice Preset management handlers
        def _load_preset_fields(pid: str | None):
            if not pid:
                return None, "", "", 42, 0.85, 1.0, 0, 3.0, 3.0, 5.0
            p = preset_manager.get_preset(pid)
            clip = preset_manager.get_preview_clip(pid)
            return (
                str(clip) if clip else None,
                p.normal_caption,
                p.moaning_caption,
                p.default_seed,
                p.truncation_factor,
                p.duration_scale,
                p.num_steps,
                p.cfg_scale_text,
                p.cfg_scale_caption,
                p.cfg_scale_speaker,
            )

        pm_select.change(
            _load_preset_fields,
            inputs=[pm_select],
            outputs=[
                pm_preview,
                pm_normal_cap,
                pm_moan_cap,
                pm_seed,
                pm_trunc,
                pm_dur_scale,
                pm_steps,
                pm_cfg_text,
                pm_cfg_cap,
                pm_cfg_spk,
            ],
        )

        def _on_save_preset(
            pid: str | None,
            ncap: str,
            mcap: str,
            seed_v: float,
            trunc: float,
            dur_scale: float,
            steps: float,
            cfg_t: float,
            cfg_c: float,
            cfg_s: float,
        ):
            if not pid:
                return "⚠️ ベース音声プリセットを選択してください。"
            preset_manager.update_preset(
                pid,
                normal_caption=ncap,
                moaning_caption=mcap,
                default_seed=int(seed_v),
                truncation_factor=float(trunc),
                duration_scale=float(dur_scale),
                num_steps=max(0, int(steps or 0)),
                cfg_scale_text=float(cfg_t),
                cfg_scale_caption=float(cfg_c),
                cfg_scale_speaker=float(cfg_s),
            )
            return f"✅ ベース音声プリセット `{pid}` のテンプレート設定をDriveへ保存しました。"

        pm_save_btn.click(
            _on_save_preset,
            inputs=[
                pm_select,
                pm_normal_cap,
                pm_moan_cap,
                pm_seed,
                pm_trunc,
                pm_dur_scale,
                pm_steps,
                pm_cfg_text,
                pm_cfg_cap,
                pm_cfg_spk,
            ],
            outputs=[pm_msg],
        )

        def _on_create_setting_from_voice(pid: str | None):
            if not pid:
                return (
                    gr.update(),
                    "⚠️ ベース音声プリセットを選択してください。",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            vp = preset_manager.get_preset(pid)
            created = spm.create_from_voice_preset(vp)
            sp_choices = _sp_manage_choices()
            os_choices = _os_setting_choices()
            uni_choices = _unified_choices()
            return (
                _header_md(),
                f"✨ ベース音声 `{vp.display_name}` から設定プリセット **`{created.display_name}`** を作成しました。上の「設定プリセット管理」で編集できます。",
                gr.update(choices=sp_choices, value=created.setting_id),
                gr.update(choices=os_choices),
                gr.update(choices=uni_choices),
                gr.update(choices=uni_choices),
                gr.update(choices=uni_choices),
            )

        pm_create_setting_btn.click(
            _on_create_setting_from_voice,
            inputs=[pm_select],
            outputs=[
                header_md,
                pm_msg,
                sp_select,
                os_setting_preset,
                nb_default_speaker,
                nb_narrator_speaker,
                nb_map_preset,
            ],
        )

        def _on_add_preset(game: str, spk: str, files: list[str] | None):
            try:
                created = preset_manager.create_custom_preset(
                    speaker_name=spk,
                    game_title=game,
                    audio_files=files or [],
                )
                choices = _preset_choices()
                os_v_choices = _os_voice_choices()
                sp_v_choices = _sp_voice_choices()
                uni_choices = _unified_choices()
                return (
                    _header_md(),
                    f"✅ 新規ベース音声プリセット `{created.display_name}` を追加しました。",
                    gr.update(choices=choices, value=created.preset_id),
                    gr.update(choices=os_v_choices, value=created.preset_id),
                    gr.update(choices=sp_v_choices),
                    gr.update(choices=uni_choices),
                    gr.update(choices=uni_choices),
                    gr.update(choices=uni_choices),
                )
            except Exception as exc:
                return (
                    gr.update(),
                    f"❌ 追加エラー: {exc}",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )

        new_add_btn.click(
            _on_add_preset,
            inputs=[new_game, new_speaker, new_files],
            outputs=[
                header_md,
                new_add_msg,
                pm_select,
                os_preset,
                sp_voice_preset,
                nb_default_speaker,
                nb_narrator_speaker,
                nb_map_preset,
            ],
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
                return "⚠️ ベース音声プリセットが登録されていません。"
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

        # Initialize Tab 3 editors on page load
        demo.load(
            _load_setting_preset_fields,
            inputs=[sp_select],
            outputs=[
                sp_display_name,
                sp_voice_preset,
                sp_preview,
                sp_voice_cap,
                sp_normal_cap,
                sp_moan_cap,
                sp_cap_override,
                sp_notes,
                sp_style,
                sp_apply_note,
                sp_seed,
                sp_trunc,
                sp_dur_scale,
                sp_steps,
                sp_cfg_text,
                sp_cfg_cap,
                sp_cfg_tag,
                sp_cfg_spk,
                sp_cfg_voice,
            ],
        )
        demo.load(
            _load_preset_fields,
            inputs=[pm_select],
            outputs=[
                pm_preview,
                pm_normal_cap,
                pm_moan_cap,
                pm_seed,
                pm_trunc,
                pm_dur_scale,
                pm_steps,
                pm_cfg_text,
                pm_cfg_cap,
                pm_cfg_spk,
            ],
        )

        def _on_reload_presets():
            preset_manager.reload()
            spm.reload()
            voice_choices = _preset_choices()
            os_v_choices = _os_voice_choices()
            first_voice_id = voice_choices[0][1] if voice_choices else ""
            preview_clip = (
                str(preset_manager.get_preview_clip(first_voice_id))
                if first_voice_id and preset_manager.get_preview_clip(first_voice_id)
                else None
            )
            os_sp_choices = _os_setting_choices()
            sp_m_choices = _sp_manage_choices()
            sp_v_choices = _sp_voice_choices()
            uni_choices = _unified_choices()
            first_uni = uni_choices[0][1] if uni_choices else None
            v4_choices = _legacy_v4_choices()
            return (
                _header_md(),
                gr.update(choices=os_sp_choices, value=""),
                _setting_summary_md(None),
                gr.update(choices=os_v_choices, value=first_voice_id),
                preview_clip,
                gr.update(choices=uni_choices, value=first_uni),
                gr.update(choices=uni_choices, value=first_uni),
                gr.update(choices=uni_choices, value=first_uni),
                gr.update(choices=sp_m_choices, value=_default_sp_manage_id()),
                gr.update(choices=sp_v_choices, value=first_voice_id),
                gr.update(choices=voice_choices, value=first_voice_id or None),
                gr.update(choices=v4_choices, value=v4_choices[0][1] if v4_choices else None),
            )

        reload_outputs = [
            header_md,
            os_setting_preset,
            os_setting_summary,
            os_preset,
            os_preview_audio,
            nb_default_speaker,
            nb_narrator_speaker,
            nb_map_preset,
            sp_select,
            sp_voice_preset,
            pm_select,
            sp_v4_select,
        ]
        os_reload_presets_btn.click(_on_reload_presets, outputs=reload_outputs)
        sp_reload_btn.click(_on_reload_presets, outputs=reload_outputs)

    return demo


def build_allowed_paths(layout: DriveLayout, raw_drive_root: str | Path | None = None) -> list[str]:
    """Return deduplicated allowed_paths for Gradio launch() so Google Drive files can be served."""
    candidates: list[Path] = [
        layout.root,
        layout.presets,
        layout.setting_presets,
        layout.legacy_v4_setting_presets,
        layout.engines_root,
        layout.engine_dir,
        layout.outputs,
        layout.projects,
    ]
    if raw_drive_root is not None:
        raw_p = Path(raw_drive_root).expanduser()
        candidates.append(raw_p)
        candidates.append(raw_p / "presets")
        candidates.append(raw_p / "setting_presets")
        candidates.append(raw_p / "engines")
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
    setting_preset_manager = SettingPresetManager(layout.setting_presets)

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

    app = build_studio_app(
        layout=layout,
        engine=engine,
        preset_manager=preset_manager,
        setting_preset_manager=setting_preset_manager,
    )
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
