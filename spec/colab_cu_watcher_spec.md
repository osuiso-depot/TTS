# Google Colab コンピューティングユニット自動計測・ロガー仕様書（プランA）

- **文書ID**: `SPEC-COLAB-CU-WATCHER`
- **作成日**: 2026-12-09
- **ステータス**: Draft（計画策定済み・未実装）
- **対象環境**: Windows 10/11 (PowerShell 7 / IDE 統合ターミナル) + WSL2 (Ubuntu 等)

---

## 1. 目的と背景

Google Colab の有料ランタイム利用時、Web ブラウザを開かずにローカル IDE / ターミナルからコンピューティングユニット（Compute Units: CU）の残高を取得し、**1 セッションあたりの消費 CU を自動算出してログに残す仕組み**を構築する。

### 1.1 方式選定の理由（なぜプラン A か）

検討した 4 方式のうち、**プラン A（WSL2 上の公式 CLI `google-colab-cli` をローカル監視する方式）** を採用する。

| 方式 | 概要 | 採否と理由 |
| :--- | :--- | :--- |
| **プラン A（採用）** | WSL2 の `colab usage` をローカルから定期ポーリングし、`Active assignments` の遷移で自動記録 | **採用**。ノートブック無改造・クラッシュ耐性あり・トークンがローカル完結・microVM 不要。 |
| プラン B（将来拡張） | プラン A ＋ ノートブック/アプリ側ジョブログの時間帯突き合わせによるジョブ単価按分 | プラン A 運用後の拡張フェーズとして位置づける。 |
| プラン C（見送り） | Colab ノートブック内で完結計測（GPU レート概算 or Secrets にトークン格納） | ゲスト VM に残高取得 API がなく、セル終了 ≠ 課金終了・OOM 時ロスト・クラウドへのトークン保管リスクがあるため見送り。 |
| プラン D（見送り） | WSL2 上のコンテナ / microVM へ CLI を隔離 | WSL2 自体が軽量 VM であり、個人開発の計測用途としてはオーバースペックなため見送り。 |

> **補足**: 公式 REST API (`colaboratory.googleapis.com`) の `GetSubscription` は契約プラン種別（`FREE` / `PRO` / `PRO_PLUS`）のみを返し、CU 残高フィールドは公開されていない。残高・消費レートを取得できる公式手段は `google-colab-cli` の `colab usage` である。

---

## 2. システム構成

```text
[Windows IDE ターミナル (PowerShell)]
   └─ python scripts/colab_cu_watcher.py (定期ポーリング / 状態管理)
         │  wsl bash -lc "colab usage"
         ▼
[WSL2 (Ubuntu 等)]
   └─ google-colab-cli (+ keyrings.alt で OAuth2 トークン永続化)
         │  HTTPS (OAuth2 Bearer)
         ▼
[Google Colab Backend (/tun/m/ccu-info)]
         │
         ▼
[ローカルログ: work/logs/colab_usage_log.jsonl]  ※ .gitignore 対象
```

### 2.1 リポジトリ内の想定配置

| パス | 役割 | Git 管理 |
| :--- | :--- | :--- |
| `spec/colab_cu_watcher_spec.md` | 本仕様書 | 対象 |
| `scripts/colab_cu_watcher.py` | 監視・消費量算出スクリプト（標準ライブラリのみ） | 対象 |
| `tests/test_colab_cu_watcher.py` | パーサ・状態遷移のユニットテスト | 対象 |
| `work/logs/colab_usage_log.jsonl` | セッション消費ログ（JSONL） | **対象外**（`work/` は `.gitignore` 済み） |

---

## 3. 機能仕様

### 3.1 データ取得仕様

Windows 側の Python プロセスから、非対話ログインシェル経由で WSL2 上の `colab usage` を呼び出す。

- **実行コマンド**: `wsl [-d <distro>] bash -lc "colab usage"`
  - `bash -lc` を挟むことで、非対話実行時でも `~/.local/bin`（`uv tool` 配置先）の `PATH` を確実に解決する。
- **想定標準出力**:
  ```text
  Current balance: 376.60 compute units
  Usage rate: 1.96/hr
  Active assignments: 1
  ```
- **パース対象項目**:
  - `balance` (`float`): `Current balance:\s*([0-9]+(?:\.[0-9]+)?)`
  - `rate_per_hr` (`float`): `Usage rate:\s*([0-9]+(?:\.[0-9]+)?)`
  - `active_assignments` (`int`): `Active assignments:\s*([0-9]+)`

### 3.2 状態遷移仕様（3 状態ステートマシン）

Colab ランタイム終了直後の課金反映ラグを吸収し、異常終了（OOM・タイムアウト・ブラウザ切断）でも漏れなく計測するため、以下の 3 状態で管理する。

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> IDLE : active == 0 (基準残高を更新)
    IDLE --> RUNNING : active >= 1 (開始時刻・開始残高を記録)
    RUNNING --> RUNNING : active >= 1 (レート時間積算を更新)
    RUNNING --> SETTLING : active == 0 (終了時刻を記録し反映待ち開始)
    SETTLING --> RUNNING : active >= 1 (待機中の再接続→継続扱い)
    SETTLING --> IDLE : active == 0 かつ settle_sec 経過 (差分確定・JSONL出力)
```

1. **`IDLE`** (`active_assignments == 0`)
   - 直近の `balance` を `last_idle_balance` として保持する。
   - `active_assignments >= 1` を検知したら、`start_balance = last_idle_balance`（初回起動直後から稼働中だった場合は現在値）で `RUNNING` に遷移する。
2. **`RUNNING`** (`active_assignments >= 1`)
   - ポーリングごとに経過時間（時間単位）× `rate_per_hr` を `estimated_cu` に加算する。
   - `max_rate_per_hr` と `max_active` を更新する。
   - `active_assignments == 0` を検知したら、`ended_at` を記録して `SETTLING` に遷移する。
3. **`SETTLING`** (`active_assignments == 0` 検知後の反映待ち)
   - `settle_sec`（既定 180 秒）経過するまで確定を待つ。
   - 待機中に `active_assignments >= 1` に戻った場合は `ended_at` をクリアして `RUNNING` に復帰する。
   - `settle_sec` 経過後、その時点の `balance` を確定残高として消費量を算出し、JSONL へ 1 レコード追記して `IDLE` に戻る。

### 3.3 消費量算出ロジック

2 種類の消費量を併記記録する。

- **実測消費量 (`consumed_cu_actual`)**: `round(start_balance - end_balance, 2)`
- **レート積算推定量 (`consumed_cu_estimated`)**: `round(Σ(rate_per_hr × Δt_hr), 2)`
  - 数分間の超短時間実行では Colab 側の小数第 2 位丸めにより実測値が `0.00` になる場合があるため、推定値を補完指標として残す。

### 3.4 CLI オプション仕様

| オプション | 型 | デフォルト値 | 説明 |
| :--- | :--- | :--- | :--- |
| `--interval` | `int` | `60` | ポーリング間隔（秒） |
| `--settle-sec` | `int` | `180` | セッション終了後の課金反映待ち時間（秒） |
| `--log` | `Path` | `work/logs/colab_usage_log.jsonl` | JSONL 出力先パス |
| `--wsl-distro` | `str \| None` | `None` | 特定の WSL2 ディストリ名を指定する場合に使用 |

### 3.5 ログ出力スキーマ（JSONL）

1 セッション完了ごとに 1 行の JSON オブジェクトを追記する（UTF-8）。

```json
{
  "started_at": "2026-12-09T01:10:00+09:00",
  "ended_at": "2026-12-09T01:42:00+09:00",
  "settled_at": "2026-12-09T01:45:00+09:00",
  "duration_min": 32.0,
  "start_balance_cu": 100.0,
  "end_balance_cu": 98.95,
  "consumed_cu_actual": 1.05,
  "consumed_cu_estimated": 1.04,
  "max_rate_per_hr": 1.96,
  "max_active_assignments": 1
}
```

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `started_at` | `string (ISO 8601)` | `RUNNING` 遷移検知時刻（ローカルタイムゾーン付き） |
| `ended_at` | `string (ISO 8601)` | `active_assignments == 0` 検知時刻 |
| `settled_at` | `string (ISO 8601)` | 課金反映待ち完了・ログ確定時刻 |
| `duration_min` | `float` | `ended_at - started_at` の稼働時間（分） |
| `start_balance_cu` | `float` | セッション開始基準残高（CU） |
| `end_balance_cu` | `float` | 反映待ち後の確定残高（CU） |
| `consumed_cu_actual` | `float` | 実測消費量（`start_balance_cu - end_balance_cu`） |
| `consumed_cu_estimated` | `float` | `Usage rate` の時間積算による推定消費量 |
| `max_rate_per_hr` | `float` | セッション中の最大消費レート（CU/hr） |
| `max_active_assignments` | `int` | セッション中の最大同時ランタイム数 |

---

## 4. 非機能要件・セキュリティ設計

1. **依存ゼロのローカル監視スクリプト**: `scripts/colab_cu_watcher.py` は Python 標準ライブラリのみで構成し、プロジェクトの仮想環境（`.venv`）への追加依存を増やさない。
2. **認証情報のローカル隔離**: OAuth2 トークンは WSL2 内の keyring（`keyrings.alt`）のみに保持し、リポジトリ内・Google Drive・Colab Secrets には一切保存しない。
3. **障害耐性**: ネットワーク一時断、WSL2 応答遅延（タイムアウト 30 秒）、トークン期限切れ等で `colab usage` が失敗した場合でもプロセスを異常終了させず、標準エラーへ `WARN` を出力して次回ポーリングで再試行する。
4. **安全な停止**: `Ctrl+C` (`KeyboardInterrupt`) で正常終了する。

---

## 5. 構築・導入工程

### Step 1: WSL2 環境と `uv` の準備

```powershell
# PowerShell: 利用可能な WSL ディストリビューション確認
wsl -l -v
wsl
```

```bash
# WSL2 内: uv が未導入の場合のみインストール
which uv || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

### Step 2: `google-colab-cli` のインストール（`keyrings.alt` 同梱）

WSL2 はデスクトップ用キーリングデーモンを持たないため、`keyrings.alt` を必ず同梱する。

```bash
# uv を使用（推奨）
uv tool install google-colab-cli --with keyrings.alt

# pip を使用する場合
# pip install google-colab-cli keyrings.alt
```

> **代替認証方式（ADC）**: すでに `gcloud` CLI を WSL2 内で運用している場合は、`gcloud auth application-default login --no-launch-browser --disable-quota-project --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory` の上で `colab --auth=adc usage` を使用してもよい。

### Step 3: 初回認証と Windows 側からの疎通確認

```bash
# 1. WSL2 内で初回認証（表示された URL を Windows ブラウザで開き、認可コードを貼付）
colab usage
```

```powershell
# 2. PowerShell から非対話実行の疎通確認
wsl bash -lc "colab usage"
```

### Step 4: 監視スクリプトとユニットテストの実装

- 本仕様書 Section 3 に基づき `scripts/colab_cu_watcher.py` を実装する。
- パーサおよび状態遷移（`IDLE → RUNNING → SETTLING → IDLE`、および `SETTLING → RUNNING` 復帰、エラー時リトライ）を `tests/test_colab_cu_watcher.py` で検証する。

### Step 5: IDE ターミナルからの運用起動

```powershell
# フォアグラウンド常駐（IDE の専用ターミナルタブで実行）
python scripts/colab_cu_watcher.py --interval 60 --settle-sec 180 --log work/logs/colab_usage_log.jsonl

# バックグラウンド実行する場合
Start-Process -NoNewWindow python -ArgumentList "scripts/colab_cu_watcher.py", "--interval", "60", "--settle-sec", "180", "--log", "work/logs/colab_usage_log.jsonl"
```

### Step 6: ログ集計確認（PowerShell ワンライナー）

```powershell
Get-Content work/logs/colab_usage_log.jsonl |
  ForEach-Object { $_ | ConvertFrom-Json } |
  Format-Table started_at, duration_min, consumed_cu_actual, consumed_cu_estimated, end_balance_cu
```

---

## 6. 受け入れ条件・テスト計画

### 6.1 自動テスト（ローカル・モック）

- [ ] `colab usage` の正常出力から `balance` / `rate_per_hr` / `active_assignments` が正確にパースできる。
- [ ] フォーマット不正・終了コード非 0・タイムアウト時に例外を送出し、監視ループがクラッシュせず継続できる。
- [ ] `IDLE → RUNNING → SETTLING → IDLE` の遷移で 1 レコードのみ JSONL 出力され、差分と積算値が期待通り計算される。
- [ ] `SETTLING` 中に `active_assignments >= 1` へ戻った場合、ログを分割出力せず `RUNNING` に継続復帰する。

### 6.2 実機疎通確認（E2E）

1. Colab 未接続の状態で `python scripts/colab_cu_watcher.py --interval 15 --settle-sec 30` を起動し、`IDLE` が表示されること。
2. Colab でテスト用ランタイムへ接続し、`SESSION START` → `RUNNING` へ遷移すること。
3. Colab で「ランタイムを接続解除して削除」を実行し、`SESSION ENDED` → 30 秒後に `LOGGED` が出力され、`work/logs/colab_usage_log.jsonl` に 1 行追記されること。

---

## 7. 運用上の注意点と将来の拡張

### 7.1 注意点

- **CLI 出力仕様の変化**: `google-colab-cli` の更新で `colab usage` の表記が変更された場合は、`RE_BALANCE` / `RE_RATE` / `RE_ACTIVE` の正規表現を更新する。
- **リフレッシュトークン失効**: 長期間未使用で認証が切れた場合は、WSL2 内で `colab usage` を再実行して再認証する。
- **複数ランタイム同時起動**: 同一 Google アカウントで複数ランタイムを同時稼働した場合、`colab usage` はアカウント合算の残高・レートを返す。ログの `max_active_assignments` から同時稼働の有無を判別できる。

### 7.2 将来の拡張計画（プラン B: ジョブ単位コスト按分）

本仕様で取得した `work/logs/colab_usage_log.jsonl` は、そのままプラン B へ拡張できる設計としている。

- `src/irodori_studio/batch_runner.py` 側に「ジョブ ID・GPU 種別・開始/終了時刻・生成件数」の軽量ログを出力する。
- ローカル側の集計スクリプトで、セッション時間帯に収まるジョブ群へ `consumed_cu_actual` を稼働時間比率で按分し、**1 バッチ / 1 音声あたりの実測消費 CU** を算出する。
