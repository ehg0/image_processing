# 開発ルール

## 言語
- ユーザーとのやりとりは日本語で行う。
- README 等の md ファイル、説明文、docstring、コメントは日本語で書く。
- グラフ（matplotlib 等）のタイトル・軸ラベル・凡例は英語で書く（日本語フォントの互換性問題を避けるため）。

## 環境
- パッケージ管理は uv。依存追加は `uv add <pkg>`（開発用は `uv add --dev <pkg>`）。
- Lint / Format: `uv run ruff check --fix .` / `uv run ruff format .`
- 設定は `pyproject.toml` の `[tool.ruff]` を正とする。

## Docstring
- Google style。必要な関数にのみ書く（自明な private 関数などは省略可）。
- 記述は最小限: 関数説明（1行）、`Args`, `Returns`。`Raises` は明示的に raise する場合のみ。
- 各項目は簡潔に1行で。型は型ヒントに任せ、docstring には書かない。

```python
def wb(img: np.ndarray, gain: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """ホワイトバランス補正を行う。

    Args:
        img: 入力画像 (Bayer or RGB)。
        gain: WBゲイン。None なら自動算出。

    Returns:
        補正後画像と WB ゲイン。
    """
```

## コード
- Ruff に準拠（line-length 120, ダブルクォート）。
- 関数内のローカル変数名はできるだけ短くする（例: `h, w`, `img`, `ch`, `g`, `m`）。
  意味が通る範囲で略語を使い、冗長な名前（`stacked_array`, `target_dtype` など）は避ける。
- 引数名・公開関数名は略しすぎず意味が分かる名前にする。

## git
- `main` に直接コミットしない。作業は feature ブランチ（`feature/<内容を表す短い英語>`）を切って行う。
- まとまりごとに適宜コミットする（リファクタリング、機能変更、ドキュメントなどは分ける）。
- コミットメッセージは `[LABEL] 短めの説明` の形式（説明は日本語）。必要なら空行のあとに本文を書く。

| ラベル | 使いどころ |
|---|---|
| `ADD` | ファイル・機能の追加 |
| `CHG` | 動作や仕様が変わるコード変更 |
| `REF` | リファクタリング（動作は変えない） |
| `FIX` | バグ修正 |
| `DOC` | ドキュメント・図だけの変更 |
| `DEL` | ファイル・機能の削除 |
| `TEST` | テスト・検証用コードの追加や変更 |
| `CONF` | 設定ファイル（`pyproject.toml` `.gitignore` など）だけの変更 |

- 1 つのコミットに複数の種類が混ざるときは、最も代表的なラベルを 1 つ付ける。
- push と main へのマージは、ユーザーに頼まれたときだけ行う。
