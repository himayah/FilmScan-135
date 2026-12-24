# filmscan135

スマートフォンで撮った135白黒ネガの写真から、台形補正・切り出し・ネガポジ反転したポジ画像を作るアプリ。

**開発中。** 段階M1(土台・読み込み・送り穴の格子)まで。まだアプリとしては起動できない。
設計は、リポジトリ直下の `アプリ設計書_opus.md` と `GUI設計書_opus.md`。

## 開発の準備とテスト

```powershell
cd filmscan135
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.lock
.venv\Scripts\python -m pip install -e ".[dev]"

$env:FILMSCAN135_SAMPLES = "..\Samples"      # 実写のサンプル。なければ回帰テストはスキップされる
.venv\Scripts\python -m pytest -n 8
```

写真はリポジトリに入れない。テスト用の画像は、実行のたびに計算で作る。
