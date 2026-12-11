# 🎙️ Irodori-TTS Colab Studio

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/osuiso-depot/TTS/blob/main/colab/Irodori_TTS_Colab_Studio.ipynb)

**[Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)**（v4-Large / v4.1-Small / v4.1-Small-MF）を **Google Colab GPU + 5TB Google Drive永続ストレージ + 低認知負荷Gradio UI + ローカルAntigravityエージェント（担当Muse）** で運用するためのスタジオツールキットです。

---

## ✨ 主な機能

- **ワンクリックColab起動＆高速リスタート**
  - Colabノートブック1セル実行だけで Google Drive マウント → GPU自動識別 → 環境復元 → Gradio起動まで完結。
  - Hugging Faceモデル重み（12GB級 `v4-Large` 等）・`uv` パッケージキャッシュ・事前計算済みDACVAE潜在（`.pt`）・チャンク別生成キャッシュをすべて 5TB Google Drive へ永続化。
- **クラウドGPU自動識別**
  - **L4 (22.5GB) / A100 / H100（bf16対応）**: 最上位品質の `Irodori-TTS-v4-Large (bf16)` を自動選択。
  - **Tesla T4 (15GB・bf16非対応)**: 安定動作する `Irodori-TTS-v4.1-Small (fp32)` を自動選択。
  - UI詳細設定から **品質重視 (`v4-Large`) / バランス (`v4.1-Small`) / 高速 (`v4.1-Small-MF`, 4ステップ) / 省VRAM (`v4-Large INT8`)** をいつでも切替可能。
- **低認知負荷 3タブ Gradio Studio UI（認証保護付き）**
  - **🎙️ ワンショット音声作成**: ベース音声プリセット切替・参照サンプル試聴・絵文字クイック挿入・演出スタイル・詳細設定（話速・Seed・Truncation・Steps・CFG・キャプション）に加え、調整結果をオリジナルキャラ用の **設定プリセット** としてワンクリック保存＆復元。
  - **📖 小説・台本流し込み**: ローカルAntigravity作成の `script_job.json` 読込、または本文直接貼り付け（R18厳格モード／一般小説ナレーション込みモード切替）・話者ごとの **設定プリセット／ベース音声** 適用・テーブル微修正・冪等一括生成（途中再開対応）・個別チャンク再生成・結合音声＆個別素材ZIP一括DL・内容照合。
  - **🎭 プリセット・辞書・環境設定**: **設定プリセット管理**（ベース音声＋キャプション＋詳細設定パラメータ一式を統合編集・複製・削除）・**ベース音声プリセット管理**（参照音声素材・テンプレート既定値・新規キャラ音声追加）・R18辞書YAML編集・全キャラ潜在 `.pt` 一括事前計算。
- **参照note知見（R18音声生成仕様）の完全実装**
  - 参照記事『Irodori音声生成仕様：喘ぎ声の判定ルールと合成テキストのルール』の6ステップを完全再現。
  - span抽出（`「」`/`『』`/`（）`/単独キス擬音行・入れ子`『』`対応・場面転換3.0秒）、80字分割、`gap_after`自動計算、`◯→〇`統一・伏せ字置換＆未登録停止警告、キス音`👅`誤爆防止挿入、記号除去、オホ声/`ちゅっ`書き換え、条件①(AI)∪条件②(語彙)−例外、パターンC`🥵`挿入、衝突検査、構造＆内容照合。

---

## 🏛️ アーキテクチャ

```text
[ローカルPC]
  ├── D:\Dataset\GalGame ──(build_galgame_presets.py)──▶ drive_upload/IrodoriTTS/ (.gitignore)
  └── Antigravity Agent (.agent/skills/irodori-muse)  ──▶ script_job.json
                                                               │ (Drive経由 or UIアップロード)
[Google Drive 5TB: /MyDrive/IrodoriTTS/]                       ▼
  ├── hf_cache/        (v4-Large / v4.1-Small / DACVAE / SilentCipher 重みキャッシュ)
  ├── env_cache/       (uv / pip キャッシュ → Colabリスタートを高速化)
  ├── presets/         (ベース音声プリセット: 参照音声 + DACVAE事前計算 .pt + テンプレート既定値)
  ├── setting_presets/ (設定プリセット: オリジナルキャラ用の声質・キャプション・詳細パラメータ保存先)
  ├── config/          (R18辞書: 伏せ字置換表・喘ぎ語彙・除去記号・キャプションテンプレ)
  ├── projects/        (Antigravity作成の script_job.json 置き場)
  └── outputs/         (ワンショット音声 / 小説バッチの冪等チャンクキャッシュ・結合音声・ZIP)
                                                               ▲
[Google Colab GPU] ──(1クリック起動 .ipynb)──▶ Gradio Studio UI (share=True + 認証)
```

---

## 🚀 セットアップ手順（初回のみ）

### 1. ローカルで16名プリセット音声フォルダを生成
`D:\Dataset\GalGame` から厳選12名＋主要ヒロイン4名（Amakano+ 聖/こはる/紗雪、Shuffle2 きらら）の計16名分を抽出し、Google Drive へそのまま配置できるフォルダを生成します。

```powershell
python scripts/build_galgame_presets.py
```

生成先：`d:\AI\TTS\drive_upload\IrodoriTTS\`（`.gitignore` 対象のためGitHubには一切含まれません）

### 2. Google Drive へドラッグ＆ドロップ配置
`drive_upload\IrodoriTTS` フォルダごと、ご自身の 5TB Google Drive のマイドライブ直下（`/MyDrive/IrodoriTTS`）へアップロードしてください。
あわせて、`IrodoriTTS/config/` 内の `replacement_table.yaml`・`moaning_lexicon.yaml` にお好みの伏せ字読みや語彙を追記できます（Colab起動後のGradio UI上からも編集可能です）。

### 3. Public GitHub リポジトリへプッシュ（任意・ワンクリック起動用）
本リポジトリには音声ファイル・R18辞書本体・認証情報は一切含まれません（`.gitignore` 厳格除外済み）。
1. GitHub で Public リポジトリを作成してプッシュします。
2. `README.md` のバッジURLと `colab/Irodori_TTS_Colab_Studio.ipynb` の `STUDIO_REPO_URL`（現在は `osuiso-depot/TTS` に設定済み）がご自身のリポジトリを指していることを確認します。
   （※ GitHubを使わずに試したい場合は、本コードフォルダを `/MyDrive/IrodoriTTS/studio_code` へ配置してノートブックを実行すれば自動でDriveから読み込みます）

### 4. Colab でワンクリック起動
1. 上部の **Open in Colab** バッジをクリック（または `.ipynb` をColabで開く）。
2. `ランタイム > ランタイムのタイプを変更` で GPU（推奨: **L4** または **A100**、無料枠なら **T4**）を選択。
3. 必要なら Colab シークレット（左メニューの鍵アイコン）に `GRADIO_USER` / `GRADIO_PASS` を登録（未登録時はランダムパスワードを自動発行）。
4. セルの `▶` ボタンを押すだけ！起動完了後にログイン情報と `https://xxxx.gradio.live` URL が表示されます。

---

## 🤖 Antigravity エージェント（担当Muse）によるR18高品質台本作成

本リポジトリには `.agent/skills/irodori-muse/SKILL.md` が同梱されています。
ローカルの Antigravity で小説テキストを指定し、「この小説を `irodori-muse` でR18音声台本にして」と指示すると、エージェントが以下の流れを自動サポートします：

1. `irodori-muse extract` で span 抽出・伏せ字未登録チェック
2. 全文を通読して話者割り当て（`SKIP` / 既定話者 / キス擬音継承）
3. 文脈に基づく喘ぎ判定① ＋ 機械語彙検出② の合算・例外調整・ドライラン衝突検査
4. パターンC（`🥵`）＆ `👅` 優先ルール適用・バックアップ・構造照合
5. 完成した `script_job.json` を出力 → Colab Gradio UI「📖 小説・台本流し込み」へ読み込んで一括生成＆内容照合

---

## 🧪 ローカル検証・テスト実行

GPUのないローカルPCでも全パイプライン・音声結合・Gradio UI（モックエンジン）の動作確認が可能です。

```powershell
# 単体・結合テスト一式
pytest -v

# ローカルでモックエンジン版 Gradio UI をプレビュー起動（認証なし）
python -m irodori_studio.ui.gradio_app --drive-root .\drive_upload\IrodoriTTS --mock --no-auth
```

---

## ⚠️ セキュリティ・著作権に関する注意
- `drive_upload/`, `local_config/`, `local_projects/`, `*.wav`, `*.ogg`, `*.pt`, `*.zip` 等は `.gitignore` で除外されています。音声データや個人用辞書を Public リポジトリへ誤コミットしないようご注意ください。
- 生成音声および参照音声データセットは個人利用の範囲で適切に取り扱ってください。

