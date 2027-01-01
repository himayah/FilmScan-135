"""画面の文言(GUI設計書5.4)。判定の理由は、利用者の言葉と「次にすること」に置き換える。"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import PurePath

from ..app.batch import Frame
from ..app.roll_session import Category
from ..core.models import Confidence
from ..imaging import pipeline as P
from ..imaging import quad_roll as Q
from ..imaging.names import split_name
from ..imaging.quad_pipeline import NO_QUAD

APP = "filmscan135"
# Qt は、Mac では Ctrl の指定を ⌘ キーに読み替える。画面の文言も合わせる
CTRL, CTRL_KEY = ("⌘", "⌘") if sys.platform == "darwin" else ("Ctrl+", "Ctrl")
SELECT = "コマを選んで向きをそろえます(Ctrl+Aで全部)"
SELECT_TIP = (f"Shift か {CTRL_KEY} を押しながらクリックすると、続けて選べます。\n"
              "ダブルクリックか Enter で、1コマずつの画面に移ります")
if sys.platform == "darwin":  # Mac の書体は字の幅が広く、長い文は、いちばん小さいウィンドウに入りきらない
    SELECT = "コマを選んで回せます"
    SELECT_TIP = f"{CTRL}A で、全部のコマを選べます。\n{SELECT_TIP}"

LABELS = {
    Category.ANALYZING: "解析中",
    Category.NOT_ANALYZED: "未解析",
    Category.EXCLUDED: "書き出さない",
    Category.APPROVED: "確認済み",
    Category.REVIEW: "要確認",
    Category.MANUAL: "手動調整",
    Category.ESTIMATED: "一部推定",
    Category.AUTO: "自動",
}
NO_BOX = "枠を検出できません"

MIRROR = "裏返し(文字が鏡文字のとき)"
PERFORATION = "パーフォレーションまで含める"
RIM = "フィルムの縁まで含める"  # 送り穴のないフィルムでの、同じ欄の名前
RIM_TIP = "このフォルダの全コマを、フィルムの縁まで含めて切り出します。\nオフにすると、画像の部分だけを切り出します。"
PERFORATION_TIP = "このフォルダの全コマを、送り穴のある縁まで含めて切り出します。\nオフにすると、画像の部分だけを切り出します。"
FILM = {"full": "通常サイズ", "half": "ハーフ判", "120": "ブローニー(試験中)", "4x5": "4x5(試験中)"}  # FrameFormat.name → 文言
FILM_TIP = ("このフォルダのフィルムの種類。変えると、解析し直します。\n"
            "通常サイズは135の36×24mm、ハーフ判は18×24mm。ハーフ判では、1枚の写真に全体が写っているコマを、すべて切り出します。\n"
            "ブローニーは、1枚の写真に1コマ。コマの大きさ(6x4.5〜6x12)は自動で決まり、混ざっていてもかまいません。")
DECIDING = "枠を決めています…"
UNPROVEN = "ブローニーと4x5は、実物の写真ではまだ確かめていない、試験中の機能です。「自動」のコマも、枠を確かめてください。"
NO_GROUP = "はっきり写った、縦横比の同じコマが足りないので、ほかのコマと比べて確かめられませんでした。"
LEGEND_MOVE, LEGEND_EDGE = "Shift+ドラッグで自由に動かせます", "辺をドラッグすると動かせます"
# (ボタンの文言, 説明)。前、次の順
STEP_SPOTS = (("◀ 前の位置", "← となりの、ありうる位置へ動かす"), ("次の位置 ▶", "→ となりの、ありうる位置へ動かす"))
STEP_QUADS = (("◀ 前の候補", "← 1つ前の候補の枠に戻す"), ("次の候補 ▶", "→ ほかの、ありうる枠に替える"))
CORNERS, CORNERS_DONE = "四隅で直す", "仕上がりを見る"
CORNERS_TIP = "元の写真の上で、コマの四隅に丸を合わせます。\n大まかに置けば、近くの縁に自動で合います。"
TONE_ALL_LATER = "ハーフ判では、すべての写真の解析が終わると使えます。"
FORMATS = "対応する形式: HEIC、JPEG、PNG、TIFF"
CONDITIONS = """<p>スマートフォンで撮った、白黒ネガの写真のフォルダを選んでください。<br>1つのフォルダを、1本のフィルムとして扱います。</p>
<p>きれいに切り出すための撮り方(135):</p>
<ul>
<li>フィルムの両側の送り穴を写す(片側4個以上)</li>
<li>コマの両端の外側に、2mm以上の余白を写す</li>
<li>フィルムの表裏を、フォルダの中でそろえる(180度の回転は混ざってもかまいません)</li>
<li>模様のない、明るく均一な面の上で撮る</li>
</ul>
<p>ハーフ判、ブローニー、4x5のフィルムは、開いた後に、「フィルム」メニューで選びます。</p>
<p>元の写真は変更しません。</p>"""

_DRAG = "枠が合っていれば確定、ずれていれば枠を左右にドラッグして合わせてください。"
_EDGES = "枠が合っていれば確定、ずれていれば枠の辺を動かして合わせてください。"
_CORNERS = "コマの四隅に丸を合わせてください。大まかに置けば、近くの縁に自動で合います。"
_QUADS = "枠が合っていれば確定、違っていれば「次の候補」か「四隅で直す」で合わせてください。"

# 判定の理由 → (何が起きているか, 次にすること)。次にすることがあるものは、要確認の理由
REASONS: dict[str, tuple[str, str]] = {
    P.WEAK_EDGES: ("左右の縁がはっきり写っていません。", _DRAG),
    P.CUT: ("コマの端が写真に写っていないか、余白が足りません。写っていない部分は黒になります。", "枠が合っていれば確定してください。"),
    P.WEAK_AND_WIDTH: ("片側の縁が弱く、コマの長さがほかのコマと違います。", _DRAG),
    P.DISAGREE: ("ほかのコマとの並びと、このコマだけで見た位置が合いません。", _DRAG),
    P.SMALL_MARGIN: ("ほかの位置とも似ていて、コマの位置を決めきれません。", _DRAG),
    P.INFER_CONFLICT: ("片側の縁が見えず、ほかのコマの長さから決めた位置と、並びから決めた位置が合いません。", _DRAG),
    P.NEIGHBOR_CONFLICT: ("片側の縁が見えず、前後のコマから決めた位置が、ほかのコマの長さとも並びとも合いません。", _EDGES),
    P.OWN_LINE: ("前後のコマの並びと、このコマの中の線とで、縁の位置が合いません。", _DRAG),
    P.NO_WIDTH: ("片側の縁が見えません。はっきり写ったコマが少なく、コマの長さも決められないので、枠の大きさが違うかもしれません。", _EDGES),
    P.FILM_CUT: ("コマの途中でフィルムが切れています。", "残っている部分に" + _EDGES),
    P.END_DISAGREE: ("フィルムの切り口の近くで、コマの長さがほかのコマと違います。", _DRAG),
    P.END_HIDDEN: ("コマの縁が、フィルムの切り口に隠れているかもしれません。", _EDGES),
    P.END_UNSEEN: ("送り穴の外側が写っていないか、隠れているので、フィルムの切り口とコマの間を見分けられません。", _EDGES),
    P.OVERLAP: ("同じ写真の、隣のコマの枠と重なっています。", _DRAG),
    P.BAD_LATTICE: ("送り穴の並びがゆがんでいて、枠の位置がずれているかもしれません。", _DRAG),
    Q.WEAK_EDGE: ("コマの縁がはっきりしない辺があります。", _QUADS),
    Q.CLOSE_SECOND: ("ほかにも、コマの枠らしい四角形があります。", _QUADS),
    Q.NO_MATCH: ("縦横比の同じコマがほかになく、枠が合っているかを確かめられません。", _QUADS),
    Q.LINE_GOES_ON: ("枠の角の先にも縁が続いていて、像の中の線に合わせたかもしれません。", _QUADS),
    Q.TWO_FRAMES: ("2コマを1コマとして囲んでいるかもしれません。", _QUADS),
    Q.BAD_WIDTH: ("枠の幅が、フィルムの幅と合いません。", _QUADS),
    Q.FILM_OUTLINE: ("コマではなく、フィルムの外形に合わせたかもしれません。", _QUADS),
    Q.AT_CUT: ("コマの縁ではなく、フィルムの切り口や端に合わせたかもしれません。", _QUADS),
    Q.UNEVEN: ("枠のすぐ外の明るさが、辺によって違います。", _QUADS),
    Q.BENT_EDGE: ("1辺だけが大きく曲がっていて、像の中の線に合わせたかもしれません。", _QUADS),
    Q.OFF_CENTER: ("写真の中央が、枠の中にありません。隣のコマかもしれません。", _QUADS),
    Q.SKEWED: ("枠の角が直角になりません。", _QUADS),
    P.LEFT_INFERRED: ("片側の縁が弱いため、反対側の縁とほかのコマから推定しました。", ""),
    P.RIGHT_INFERRED: ("片側の縁が弱いため、反対側の縁とほかのコマから推定しました。", ""),
    P.WEAK_BUT_CLEAR: ("とても薄いコマですが、前後のコマとの間が透明なことから位置を確かめました。", ""),
    P.LEFT_AT_END: ("コマの縁がフィルムの切り口と重なっているため、反対側の縁とほかのコマの長さから推定しました。", ""),
    P.RIGHT_AT_END: ("コマの縁がフィルムの切り口と重なっているため、反対側の縁とほかのコマの長さから推定しました。", ""),
    P.TB_FROM_ROLL: ("上下の辺は、ほかのコマの値を使いました。", ""),
    P.NO_PHASE: ("はっきり写ったコマが少ないか、コマの並びがそろっていないため、ほかのコマと比べて確かめていません。", ""),
}

TWISTED = "四隅の丸がねじれているので、確定できません。丸をコマの角に合わせ直してください。"
_THIN = "とても薄いコマです。"
BLACK_FILM = "フィルムの端が写っていない部分は黒になります。"
BLACK_PHOTO = "写真に写っていない部分は黒になります。"
# 枠を左右にドラッグすると、信じなかった位置が使われるか、同じ推定に戻る理由。ほかの理由があっても、辺を動かすよう勧める
_EDGES_ONLY = (P.NEIGHBOR_CONFLICT, P.END_HIDDEN, P.END_UNSEEN)


def explain(category: Category, frame: Frame | None, *, moved: bool = False, pending: bool = False,
            thin: bool = False, black: str = "") -> str:
    """コマの状態の説明と、次にすること。black は、写っていない部分があるときに添える文"""
    if category is Category.ANALYZING:
        return "すべてのコマの解析が終わると、枠を確かめて調整できます。"
    if category is Category.NOT_ANALYZED or frame is None:
        return "まだ解析していません。「解析を再開」を押すと、続きから解析します。"
    if pending:
        return "この位置で、コマの縁を探しています…"
    if category is Category.EXCLUDED:
        return "このコマは書き出しません。"
    if category is Category.APPROVED:
        return "枠を確認しました。" + black
    if frame.decision.box is None:
        return _no_box(frame)
    if moved:
        return "手で調整した枠です。" + ("よければ確定してください。" if category is Category.REVIEW else "") + black
    before = _THIN if thin else ""
    if category is Category.REVIEW:
        what, todo = _reason(frame.auto.reasons, True) or ("", _DRAG)
        if todo == _DRAG and any(r in frame.auto.reasons for r in _EDGES_ONLY):
            todo = _EDGES
        return before + what + todo + (black if P.CUT not in frame.auto.reasons else "")
    what, _ = _reason(frame.auto.reasons, False) or ("四辺とも検出できました。", "")
    return (before if P.WEAK_BUT_CLEAR not in frame.auto.reasons else "") + what + black


def _reason(reasons: Sequence[str], review: bool) -> tuple[str, str] | None:
    """最初に当てはまった理由"""
    return next((REASONS[r] for r in reasons if r in REASONS and bool(REASONS[r][1]) == review), None)


def _no_box(frame: Frame) -> str:
    a = frame.analysis
    if NO_QUAD in frame.auto.reasons:
        return "コマの四辺を見つけられませんでした。" + _CORNERS
    if a.focal is not None and frame.auto.box is None:  # 計算の失敗。四隅を指定すれば、自動の判定がなくても切り出せる
        return "枠を自動で決める計算に失敗しました。" + _CORNERS
    if a.size is None:
        return f"{a.error}。ファイルが壊れていないか確かめてください。"
    if frame.auto.confidence is Confidence.FAILED and a.map is None:
        return f"{a.error}。コマの四隅に丸を合わせて確定してください。フィルムの反りは補正されません。"
    return "このコマは処理できませんでした。コマを開き直すか、「フィルム」メニューの「解析し直す」を試してください。"


def some(names: Sequence[str], limit: int = 5) -> str:
    """コマの名前を並べる。多ければ、残りは数だけ"""
    rest = len(names) - limit
    return "、".join(names[:limit]) + (f" ほか{rest}コマ" if rest > 0 else "")


def title(name: str, names: Sequence[str]) -> str:
    """画面に出すコマの名前。拡張子だけが違う写真があるときは、拡張子も付ける。ハーフ判では、書き出す名前と同じ番号を付ける"""
    photo, number = split_name(name)
    stem = PurePath(photo).stem
    clash = any(p != photo and PurePath(p).stem == stem for p in (split_name(n)[0] for n in names))
    return (photo if clash else stem) + (f"_{number}" if number else "")
