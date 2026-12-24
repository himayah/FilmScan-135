# filmscan135

スマートフォンで撮った135白黒ネガの写真から、台形補正・切り出し・ネガポジ反転したポジ画像を作るアプリ。

**開発中。** 段階M2(送り穴の格子から、コマの枠と確信度の判定)まで。まだアプリとしては起動できない。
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

全体で約1分(24スレッドのCPUの場合)。写真を使わないテストだけなら `-m "not samples"` を付ける。

## 新しいフィルムでの検証の道具

コマの枠が正しく見つかるかを、目で決めた正解と比べる(設計書11.3)。1つのフォルダを1本のフィルムとして扱う。

```powershell
# 1. 検出結果を見る前に、四辺の正解を記録する。写真のフォルダに「正解.json」ができる
.venv\Scripts\python tools\annotate.py 写真のフォルダ

# 2. 検出した枠を写真に重ねた画像と、正解との差の表を作る。写真のフォルダの「検出結果」に入る
.venv\Scripts\python tools\overlay.py 写真のフォルダ
```

`overlay.py` は、正解の記録(`正解.json`)がなければ止まる。枠を描くだけでよければ `--no-truth` を付ける。
「正解と比べられないコマ」の警告が出たら、そのコマは誤りがないと確かめられていない。記録を足すか、重ね描きの画像を目で確かめる。

`annotate.py` の操作: だいたいの位置をクリックすると拡大するので、縁の線の上をもう一度クリックする。左・右・上・下の順に進む。
N=読めない、Z=1つ戻す、Enter=保存して次のコマへ、Q=終了(次に起動すると続きから始まる)。
