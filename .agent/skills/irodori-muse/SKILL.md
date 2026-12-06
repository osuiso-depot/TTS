---
name: irodori-muse
description: >-
  小説本文から Irodori-TTS 用の高品質R18音声台本（script_job.json）を設計・照合する「担当Muse」ワークフロー。
  note記事（Irodori音声生成仕様：喘ぎ声の判定ルールと合成テキストのルール）の6ステップを厳格に再現し、
  話者割り当て・文脈喘ぎ判定①・機械語彙検出②合算・例外処理・パターンC🥵付与・衝突検査・構造照合を実行する。
---

# 担当Muse ワークフロー（Irodori-TTS R18音声生成仕様）

ユーザーが小説本文から高品質なR18音声素材を作成したいとき、このスキルに従って `irodori-muse` CLI と文脈判断（AI判断）を組み合わせ、Google Colab の Gradio Studio UI へそのまま流し込める **`script_job.json`** を作成する。

> **重要原則**:
> - 入力データ（話者一覧・キャプション・置換表・喘ぎ語彙）が不足している場合や、伏せ字 `〇/○/◯` が未登録のまま残っている場合は、**推測で埋めずに必ずユーザーへ確認してから進む**（仕様 第0節・第6.2節）。
> - 判定は必ず **表示テキスト（元の本文）** に対して行い、変換・絵文字挿入は **合成テキスト層のみ** に適用する（仕様 第1節）。
> - 地の文は音声化しないが、**話者割り当てと喘ぎ判定①の文脈判断のために地の文も含めて全文を通読する**。

---

## 0. 事前入力データの確認（第0節）

作業開始前に以下を確認する：
1. **本文テキストファイル**（場面転換は `<<<SCENE>>>` または `＊＊＊`/`***` の単独行）
2. **プリセットディレクトリ**（例: `d:\AI\TTS\drive_upload\IrodoriTTS\presets`）— 各話者の通常キャプション・喘ぎ専用キャプション・参照音声・既定話者を確認
3. **R18辞書ディレクトリ**（例: `d:\AI\TTS\drive_upload\IrodoriTTS\config`）：
   - `replacement_table.yaml`（伏せ字→読み置換表。本文に伏せ字がある場合必須）
   - `moaning_lexicon.yaml`（喘ぎ固有セリフ語彙一覧・条件②）
   - `ignore_symbols.yaml`（読み上げない記号一覧。例：`♡♥`）

---

## 1. 手順1：span抽出と仮チャンク化（機械処理）

```powershell
python -m irodori_studio.script_spec.cli extract `
  --novel "path/to/novel.txt" `
  --presets-dir "d:\AI\TTS\drive_upload\IrodoriTTS\presets" `
  --config-dir "d:\AI\TTS\drive_upload\IrodoriTTS\config" `
  --default-speaker "[作品名] キャラ名" `
  --strict-censored `
  --out "local_projects/<project>/job.json"
```

- 終了コード `2`（未登録伏せ字警告）が出た場合：
  - 推測で進めない。警告に出た未登録の `〇/○/◯` 語をユーザーに提示し、`replacement_table.yaml` へ追記してもらってから `extract` を再実行する。

---

## 2. 手順2：話者割り当て（担当Museの文脈判断）

前後の地の文込みで全spanを確認する：

```powershell
python -m irodori_studio.script_spec.cli inspect-spans --job "local_projects/<project>/job.json" --with-context
```

判断基準（仕様 第2節）：
- 前後の地の文の発話者表示、会話の往復、呼び名から話者を決定する。
- **SKIP（対象外）にするもの**：
  - プリセット／キャラクター一覧に声の指定がない話者の発話
  - 地の文中の引用・回想引用など実際の発話でないもの
  - ステータス枠など本文発話でないテキスト
- **キス擬音span（`kind: sfx`）**：原則として直前のspanの話者を引き継ぐ（先行spanがない場合は既定話者）。
- 迷うspanは一時的に `"要確認"` として全文を通読後に確定する。**未確定（`要確認`）を残したまま次工程へ進まない。**

確定した `{ "span_id": "話者名またはSKIP" }` マップを `speakers.json` に保存して適用する：

```powershell
python -m irodori_studio.script_spec.cli apply-speakers `
  --job "local_projects/<project>/job.json" `
  --speakers-json "local_projects/<project>/speakers.json" `
  --config-dir "d:\AI\TTS\drive_upload\IrodoriTTS\config"
```

---

## 3. 手順3：喘ぎ判定（条件① AI判断 ＋ 条件② 機械検出）

### 条件①「喘ぎを含む」判断基準（仕様 第4.2節）
**大原則**：「喘ぎとして演じないと不自然か」で決める。文字列だけでは決めない。
必ず前後の地の文・行為中か日常か・直前直後のセリフの連続・身体状態と反応の由来（快感か否か）を読む。

- **喘ぎ側に当てるもの**：
  - **A（純喘ぎ）**：言葉がなく、喘ぎ音と息だけ
  - **B（喘ぎ主体＋言葉の断片）**：文として完結せず、呼びかけ・拒否・短い感覚の断片だけが混ざる
  - **`「……」` のみ**：言葉がない息遣いとして A と同扱い（行為文脈）
- **外すもの**：
  - **C（言葉主体）**：文として意味を成し、喘ぎは添え物にすぎない
  - 日常の「あっ…」等（驚き・言い淀み・ため息・痛み由来）
  - 「ふぅ」等（息を整える・吐くためで快感由来でないもの）
  - 羞恥・恐怖等の反応が主のもの

判定した span番号配列を `cond1.json`（例: `[3, 4, 7, 8, 12]`）へ保存する。

---

## 4. 手順4：ドライラン → 例外検討 → パターンC適用＆バックアップ（第3.3・5.3・5.4節）

まず必ず **`--dry-run`** で確認する：

```powershell
python -m irodori_studio.script_spec.cli apply-moaning `
  --job "local_projects/<project>/job.json" `
  --cond1-json "local_projects/<project>/cond1.json" `
  --config-dir "d:\AI\TTS\drive_upload\IrodoriTTS\config" `
  --dry-run
```

ドライラン出力で確認する項目：
- `cond1_span_ids` 件数、`cond2_span_ids` 件数、**`cond2_only_span_ids`（②単独追加分）**
- `cond2_only_span_ids` の中に、文脈上どうしても通常読みに戻すべき例外（第5.3節）がないか確認し、あれば `exceptions.json` へ記載
- `conflicts`（話者×合成テキストの衝突）が **0件** であること（衝突があれば中断し、文脈でどちらの読みが正かを決定して解決する）
- `chunks_before` → `chunks_after` の推移、`caption_registration_count`

問題なければバックアップを残して本番適用する：

```powershell
python -m irodori_studio.script_spec.cli apply-moaning `
  --job "local_projects/<project>/job.json" `
  --cond1-json "local_projects/<project>/cond1.json" `
  --exceptions-json "local_projects/<project>/exceptions.json" `
  --config-dir "d:\AI\TTS\drive_upload\IrodoriTTS\config" `
  --backup-dir "local_projects/<project>/backups"
```

---

## 5. 手順5〜6：構造照合 → Colab Gradio UI へ引き渡し＆内容照合

```powershell
python -m irodori_studio.script_spec.cli verify --job "local_projects/<project>/job.json"
```

1. 構造照合（`structural_only`）の合格を確認し、ユーザーへ以下を明記して報告する：
   - 照合レベル（`structural_only` か、Colab生成後に `structural_and_content` まで行ったか）
   - span総数・チャンク総数・話者別件数・sfx件数・条件①/②/②単独/合算/例外/衝突件数
2. 完成した `local_projects/<project>/job.json` を Google Drive の `/MyDrive/IrodoriTTS/projects/` へ配置するか、ColabのGradio UI「📖 小説・台本流し込み」タブへアップロードして一括冪等生成を行う。
3. 生成後、Gradio UI上の「🔍 内容照合（独立再生成ハッシュ検証）」ボタンでサンプル一致・隣接重複ゼロを確認する（不合格範囲が出た場合は、仕様第8節どおり該当話者の最初の不良チャンク〜最終チャンクを作り直して再照合する）。

