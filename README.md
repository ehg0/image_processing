# image_processing

RAW 画像処理のユーティリティ集。

## 導入方法 (uv)

### 1. uv のインストール

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

macOS / Linux:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. 環境の構築

このリポジトリは `pyproject.toml` と `uv.lock` を含むので、`uv init` は不要。クローンして `uv sync` するだけで、Python 3.12 と依存パッケージ (開発用の Ruff を含む) が `.venv` に入る。

```sh
git clone <リポジトリの URL>
cd image_processing
uv sync
```

### 3. 実行

```sh
uv run python <スクリプト>.py
```

### よく使うコマンド

| 内容 | コマンド |
|---|---|
| 依存の追加 | `uv add <pkg>` |
| 開発用依存の追加 | `uv add --dev <pkg>` |
| Lint | `uv run ruff check --fix .` |
| Format | `uv run ruff format .` |
| 一時的に依存を足して実行 (pyproject は変えない) | `uv run --with <pkg> python <スクリプト>.py` |

### 参考: 新規プロジェクトを uv で作る場合

```sh
uv init <プロジェクト名>
cd <プロジェクト名>
uv add numpy scipy
```
