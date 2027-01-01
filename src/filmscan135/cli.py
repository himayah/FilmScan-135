"""コマンドラインからの一括処理。

    filmscan135-cli 写真のフォルダ [--mirror] [--perforation] [--format tiff] ...

1つのフォルダを1本のフィルムとして、解析・判定・書き出しを行う。手動の指定はできず、画面で決めた設定
(filmscan135.json)も使わない。
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from threading import Event

from .app.batch import ContactSheet, ExportStatus, Frame, Workers, output_folder, plan_export
from .app.logs import logging_to_file
from .app.roll_session import SettleJob
from .app.sidecar import Sidecar
from .app.strips import StripStore, clean_cache
from .core.exceptions import FilmScanError
from .core.models import Confidence, FrameFormat, RollSettings
from .imaging.constants import BROWNIE, FULL, HALF, SHEET
from .imaging.loader import list_images
from .imaging.names import split_name
from .imaging.quad_pipeline import placed
from .imaging.roll import mixed_film
from .imaging.saver import EXTENSIONS, ON_CONFLICT

log = logging.getLogger(__name__)

LABELS = {Confidence.HIGH: "自動", Confidence.ESTIMATED: "一部推定", Confidence.REVIEW: "要確認", Confidence.FAILED: "失敗"}


def _quality(text: str) -> int:
    n = int(text)
    if not 1 <= n <= 95:  # Pillow は 95 を超える値を勧めていない
        raise argparse.ArgumentTypeError("1〜95 で指定してください")
    return n


def _jobs(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("1以上で指定してください")
    return n


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="filmscan135-cli", description="白黒ネガの写真から、ポジ画像を作る")
    ap.add_argument("folder", type=Path, help="写真のフォルダ。1つのフォルダを1本のフィルムとして扱う。サブフォルダは読まない")
    ap.add_argument("--out", type=Path, help="書き出し先(既定は、写真のフォルダの中の positive)")
    ap.add_argument("--format", choices=EXTENSIONS, default="jpeg", help="jpeg=8bit、tiff=16bit(既定は jpeg)")
    ap.add_argument("--quality", type=_quality, default=94, help="JPEGの品質(既定は 94)")
    film = ap.add_mutually_exclusive_group()
    film.add_argument("--half", action="store_const", dest="film", const=HALF, default=FULL,
                      help="ハーフ判(18×24mm)のフィルム。1枚の写真に全体が写っているコマを、すべて切り出す")
    film.add_argument("--120", action="store_const", dest="film", const=BROWNIE,
                      help="ブローニーのフィルム。1枚の写真に1コマ。大きさ(6x4.5〜6x12)は自動で決まる。実物の写真では確かめていない")
    film.add_argument("--4x5", action="store_const", dest="film", const=SHEET, help="4x5のシートフィルム。実物の写真では確かめていない")
    ap.add_argument("--mirror", action="store_true", help="裏返しに写したフィルム。左右を反転する")
    ap.add_argument("--perforation", action="store_true", help="パーフォレーション(送り穴)まで含めて切り出す。--120 と --4x5 では、フィルムの縁まで")
    ap.add_argument("--on-conflict", choices=ON_CONFLICT, default="suffix",
                    help="同じ名前のファイルがあるとき。suffix=番号を付ける(既定)、overwrite=上書き、skip=書き出さない")
    ap.add_argument("--include-unreviewed", action="store_true", help="要確認のコマも書き出す。付けなければ除く")
    ap.add_argument("--contact-sheet", action="store_true", help="書き出すコマを1枚に並べた画像(コンタクトシート)も作る")
    ap.add_argument("--jobs", type=_jobs, help="同時に動かすプロセスの数(既定は、空きメモリとCPUから決める)")
    return ap


def _names(names) -> str:
    """コマの名前。ハーフ判では、写真の中での番号を付ける(IMG_0001.HEIC の2)"""
    return ", ".join(photo if n is None else f"{photo} の{n}" for photo, n in map(split_name, names))


def _progress(text: str, end: bool = False) -> None:
    if sys.stdout.isatty():
        print(f"\r{text}", end="\n" if end else "", flush=True)


def main(argv: list[str] | None = None) -> int:
    """終了コード: 0=すべて書き出した(除いた要確認を含む)、1=失敗や中止がある、2=指定の誤り"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # 画面の文字コードで表せないファイル名で止まらない
    ap = _parser()
    o = ap.parse_args(argv)
    if not o.folder.is_dir():
        ap.error(f"フォルダがありません: {o.folder}")
    settings = RollSettings(include_perforation=o.perforation, mirror=o.mirror, output_dir=o.out,
                            output_format=o.format, jpeg_quality=o.quality, on_conflict=o.on_conflict, contact_sheet=o.contact_sheet,
                            film_format=o.film.name)
    try:
        out = output_folder(o.folder, settings)
    except ValueError as ex:
        ap.error(str(ex))
    photos = list_images(o.folder)
    if not photos:
        ap.error(f"写真がありません: {o.folder}(対応する形式: HEIC、JPEG、PNG、TIFF)")

    cancel = Event()
    previous = signal.signal(signal.SIGINT, lambda *_: cancel.set())
    with logging_to_file():
        clean_cache()
        strips = StripStore(len(photos) * (1 if o.film == FULL else 2))
        try:
            return _run(o, photos, settings, out, cancel, strips)
        except FilmScanError as ex:
            log.exception("途中で止まった")
            print(f"{ex.user_message}({ex})", file=sys.stderr)
            return 1
        except Exception:
            log.exception("途中で止まった")
            raise
        finally:
            strips.close()
            signal.signal(signal.SIGINT, previous)


def _run(o: argparse.Namespace, photos: list[Path], settings: RollSettings, out: Path, cancel: Event,
         strips: StripStore) -> int:
    start = time.perf_counter()
    with Workers(o.jobs) as workers:
        print(f"{o.folder}  {len(photos)}枚(同時に{workers.n}枚ずつ処理)")
        if Sidecar(o.folder).exists():
            print("画面で決めた設定(裏返し、確定、書き出さない、など)は使いません。必要なものは引数で指定してください")
        found: dict[str, list] = {}
        for a in workers.analyze(photos, cancel, o.film):
            done = len(found)
            found.setdefault(a.path.name, []).append(strips.put(a))
            if len(found) > done:  # 数えるのは写真。同じ写真の2コマ目では、行を出し直さない
                _progress(f"解析しています {len(found)} / {len(photos)}", len(found) == len(photos))
        if cancel.is_set():
            print("中止しました。書き出したファイルはありません")
            return 1
        frames, roll = _decide([a for p in photos for a in found[p.name]], strips, workers, cancel)
        if cancel.is_set():  # 判定していないコマがある
            print("中止しました。書き出したファイルはありません")
            return 1
        _report(frames, roll, o.film)
        plan = plan_export(o.folder, photos, frames, settings, include_unreviewed=o.include_unreviewed)
        sheet = ContactSheet(o.folder, plan.jobs, settings)
        results = []
        for r in sheet.collect(workers.export(plan.jobs, settings, cancel), cancel):
            results.append(r)
            _progress(f"書き出しています {len(results)} / {len(plan.jobs)}", len(results) == len(plan.jobs))

    count = Counter(r.status for r in results)
    print(f"\n書き出し {count[ExportStatus.SAVED]}コマ → {out}({time.perf_counter() - start:.0f}秒)")
    if sheet.path:
        print(f"コンタクトシート {sheet.path.name}")
    if sheet.error:
        print(f"コンタクトシートを作れませんでした: {sheet.error}")
    if count[ExportStatus.SKIPPED]:
        print(f"同じ名前のファイルがあるので書き出さなかったコマ {count[ExportStatus.SKIPPED]}コマ")
    if plan.unreviewed:
        what = "確かめていない要確認のコマを含みます" if o.include_unreviewed else \
            "要確認のコマは除きました(書き出すには --include-unreviewed)"
        print(f"{what}: {len(plan.unreviewed)}コマ  {_names(plan.unreviewed)}")
    if plan.no_frame:
        print(f"枠を決められず、書き出せなかったコマ {len(plan.no_frame)}コマ  {_names(plan.no_frame)}")
    for r in results:
        if r.status is ExportStatus.FAILED:
            print(f"失敗 {_names([r.frame_id])}: {r.error}({r.detail})")
    if count[ExportStatus.CANCELLED]:
        print(f"中止しました。残り {count[ExportStatus.CANCELLED]}コマは書き出していません")
    return 1 if plan.no_frame or sheet.error or count[ExportStatus.FAILED] or count[ExportStatus.CANCELLED] else 0


def _decide(items, strips: StripStore, workers: Workers | None = None, cancel: Event | None = None):
    """ロール値と、全コマの判定。判定の計算に失敗したコマは「失敗」になり、ほかのコマは続ける"""
    settled = SettleJob(0, 0, tuple(items), {}, strips, workers and (lambda: nullcontext(workers)), cancel).run()
    return [Frame(placed(a, d), d, d) for a in items for d in [settled.auto[a.frame_id]]], settled.roll


def _report(frames: list[Frame], roll, film: FrameFormat = FULL) -> None:
    for f in frames:
        d = f.decision
        print(f"  {_names([f.analysis.frame_id])}  {LABELS[d.confidence]}{'  180度回転' if d.turned else ''}"
              f"{'  ' + ' / '.join(d.reasons) if d.reasons else ''}")
    count = Counter(f.decision.confidence for f in frames)
    print("  ".join(f"{LABELS[c]} {count[c]}" for c in Confidence))
    if film.film:
        if len(frames) > 1 and not roll:
            print("縦横比のそろったコマが足りず、ほかのコマと比べて確かめられませんでした")
        return
    if roll.phi is None and not mixed_film(roll):
        print("ロールの基準を求められませんでした。確信度を下げて続けます")
    if mixed_film(roll):
        print("別のフィルムが混ざっている可能性があります" + (f": {_names(roll.mixed)}" if roll.mixed else ""))


if __name__ == "__main__":
    sys.exit(main())
