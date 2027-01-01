"""データの型(設計書3.2)。座標系は設計書3.1。

配列を持つ型は eq=False とし、比較は同一性で行う(配列どうしの == は真偽値にならないため)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np


class Confidence(str, Enum):
    HIGH = "high"  # 四辺とも整合
    ESTIMATED = "estimated"  # 一部をロール値や反対側の辺から推定
    REVIEW = "review"  # 要確認
    FAILED = "failed"  # 孔が見つからない等。四隅の手動指定だけ可能
    # 「手動」は確信度ではなく FrameSettings の有無で判断する


class EdgeSource(str, Enum):
    MEASURED = "measured"
    INFERRED = "inferred"  # 反対側の辺と、ロールのコマ長・位相から推定
    ROLL = "roll"  # ロール値
    PLACEHOLDER = "placeholder"  # 仮置き
    MANUAL = "manual"


@dataclass(frozen=True)
class FrameFormat:
    """判型ごとの寸法 [mm]。値は imaging.constants の FULL、HALF、BROWNIE、SHEET。

    送り穴のないフィルム(film がある)では、名前と film のほかは使わない
    """

    name: str  # 設定に保存する名前
    pitch: float = 0.0  # コマ送り
    widths: tuple[float, float] = (0.0, 0.0)  # コマ長の範囲
    width: float = 0.0  # 基準のコマが足りないときのコマ長
    tb: tuple[float, float] = (0.0, 0.0)  # 同じく、上下辺の位置
    tb_range: tuple[float, float] = (0.0, 0.0)  # 上下辺を探す、前後の幅。単独判定 / 最終決定
    tb_sd: float = 0.0  # 置いた向きの判別に使う、上下辺の位置のばらつきの目安
    gap_start: float = 0.0  # 隣のコマの縁を探す、縁からの距離
    candidate_range: float = 0.0  # 手動で動かすときの、中央からの範囲
    quad_aspect: float = 0.0  # 四隅の指定で切り出すときの、高さ/幅(幅はフィルムの長手方向)
    film: str | None = None  # 送り穴のないフィルムの種類。imaging.quad_finder の STRIP(ブローニー)か SHEET(4x5)
    single: bool = True  # 1枚の写真に1コマ。偽なら、何コマ写っているかは解析するまで分からない


@dataclass(frozen=True, eq=False)
class FilmMap:
    """フィルム座標 (u, v) [mm] → 元画像 [px]。計算は imaging.lattice.film_to_px。"""

    H: np.ndarray  # 3x3
    coef: np.ndarray | None  # 残差の多項式 (4または8)x2 [px]
    u_range: tuple[float, float]  # 多項式を使う範囲。外側は端の値で止める
    curl: tuple[float, float] = (0.0, 0.0)  # 反りでフィルムの中央が大きく写る割合と、そのとき動かない u。ハーフ判だけ


@dataclass(frozen=True)
class EdgeCurve:
    """t∈[-1,1] に対して x(t) = pos + tilt·t + bow·(1−t²)"""

    pos: float
    tilt: float
    bow: float
    score: float  # 0〜1が目安。負もありうる
    source: EdgeSource

    def at(self, t):
        return self.pos + self.tilt * t + self.bow * (1 - t * t)

    @property
    def mid(self) -> float:
        """辺の中央の位置"""
        return self.pos + self.bow

    @property
    def mean(self) -> float:
        """辺の平均の位置"""
        return self.pos + self.bow * 2 / 3


@dataclass(frozen=True)
class FrameBox:
    left: EdgeCurve
    right: EdgeCurve
    top: EdgeCurve
    bottom: EdgeCurve

    @property
    def width(self) -> float:
        """辺の中央で測ったコマ長"""
        return self.right.mid - self.left.mid

    @property
    def center(self) -> float:
        return (self.left.mid + self.right.mid) / 2


@dataclass(frozen=True, eq=False)
class Placement:
    """送り穴のないフィルムの、決めた四角形と、それに合わせた座標(設計書4.12)。

    座標の単位は、コマの短辺を24とした長さ。135の mm と同じくらいの大きさになるので、mm で決めた定数をそのまま使える
    """

    map: FilmMap
    u: tuple[float, float]  # 帯の範囲
    v: tuple[float, float]
    quad_px: tuple[tuple[float, float], ...]  # 四隅。左上から時計回り
    resolution: float  # 元画像の解像度 [px/単位]
    mm: float  # 1単位の実寸の目安 [mm]
    rim: float  # 「フィルムの縁まで含める」ときに、四辺から外へ広げる幅


@dataclass(frozen=True)
class LatticeInfo:
    n_holes: int
    rms_h_mm: float  # 射影変換だけの残差
    rms_mm: float  # 多項式で補正した後の残差
    px_per_mm: float
    vertical: bool
    row_shift: int
    shear_deg: float


@dataclass(frozen=True, eq=False)
class FrameAnalysis:
    """第1パスの結果。失敗したコマ(error がある)では、path より後の、求められなかった値が None になる"""

    frame_id: str  # 拡張子付きファイル名。ハーフ判では、その後に "|1" のような番号。識別はすべてこれで行う
    path: Path
    size: tuple[int, int] | None  # 幅、高さ。None=画像を読めなかった
    map: FilmMap | None
    lattice: LatticeInfo | None
    u0: float | None
    u1: float | None  # 写っている長手方向の範囲(コマの高さの中央で)
    visible: tuple[float, float] | None  # コマの高さ全体が写っている長手方向の範囲
    strip: np.ndarray | None  # 検出用の帯 float16、40px/mm。切り口より外は塗りつぶしてある。階調の計算には使わない
    coarse_c: float | None
    coarse_margin: float | None
    box0: FrameBox | None  # 単独判定
    error: str | None = None  # 画面に出す文言。詳しい理由はログに残す
    film: tuple[float, float] = (-np.inf, np.inf)  # フィルムのある長手方向の範囲。±inf=その側に切り口が写っていない
    gaps: tuple[float, ...] = ()  # 隣のコマとの間の幅。両側の縁がはっきり測れた所だけ
    film_mid: tuple[float, float] = (-np.inf, np.inf)  # film と同じ範囲を、コマの高さの中央で。切り口が傾くと違う
    format: FrameFormat | None = None  # 判型。None=通常サイズ
    around: float | None = None  # コマを探す範囲の中央。None=写っている範囲の中央
    unsure: tuple[tuple[float, float], ...] = ()  # 切り口かコマの間かを決められない、長手方向の範囲。ハーフ判だけ
    # ここから下は、送り穴のないフィルムだけ。strip は、帯ではなく写真全体の符号化グレー uint8 になる。
    # 四角形は第2パスや手の指定で変わるので、map と u0、u1 も、そのたびに placed で置き換える
    focal: float | None = None  # 焦点距離 [px]。None=送り穴のあるフィルムか、写真を読めなかった
    found: tuple = ()  # 四角形の候補。quad_finder.Found
    place: Placement | None = None

    @property
    def resolution(self) -> float:
        """元画像の解像度 [px/mm]。送り穴のないフィルムでは [px/単位]"""
        return self.place.resolution if self.place else self.lattice.px_per_mm


@dataclass(frozen=True)
class RollValues:
    phi: float | None  # None=基準が足りない、または位相がそろわない
    width: float
    top: float
    bottom: float
    n_frames: int  # 多い方の向きに置いたコマの値
    turned: tuple[str, ...] = ()  # 180度回して置かれた基準コマ。空なら逆向きは考えない。ハーフ判では、基準でないコマも含む
    mixed: tuple[str, ...] = ()  # 別のフィルムの疑いがあるコマ。警告の要否は roll.mixed_film で決める
    width_sd: float = 0.05  # 基準コマのコマ長のばらつき。片側の縁を推定するときの重みに使う
    phase_sd: float = 0.05  # 同じく、位相のばらつき
    gap: float | None = None  # コマとコマの間の幅。None=標本が足りない、またはコマ送りが不規則


@dataclass(frozen=True, eq=False)
class DisplayStrip:
    """階調の決定とプレビューに使う帯。範囲は FrameAnalysis.strip と同じ"""

    u0: float
    ln_lum: np.ndarray  # ln(線形輝度) float32(縮めた帯は float16)。写真の外は -20
    rgb: np.ndarray  # ネガの表示用 uint8
    film: tuple[float, float] = (-np.inf, np.inf)  # FrameAnalysis.film と同じ
    ppm: float = 40  # サムネイル用に縮めた帯(render.shrink_strip)では、これより小さい
    v0: float = -4.5  # 帯の上端(strip.V0)。送り穴のないフィルムでは、コマごとに違う
    map: FilmMap | None = None  # 帯を作った写像。送り穴のないフィルムで、四角形が変わったかを調べる
    holes: bool = True  # 送り穴のあるフィルム


@dataclass(frozen=True)
class ToneParams:
    """1コマに1組。プレビューと書き出しで同じものを使う"""

    surface: tuple[float, ...] | None  # 未露光面の係数。None=面を使わない
    surface_center: float
    surface_top: float  # 係数の基準の u と、値の上限を決める明るさ
    flat_level: float  # surface が None のときに使う一定の明るさ
    lo: float
    hi: float
    gamma: float


@dataclass(frozen=True)
class FrameDecision:
    """第2パスの結果"""

    box: FrameBox | None  # FAILED のときだけ None
    confidence: Confidence
    reasons: tuple[str, ...]
    turned: bool = False  # 180度回して置かれたコマと判定した
    # ここから下は、送り穴のないフィルムだけ
    place: Placement | None = None  # box の座標
    others: tuple[tuple[tuple[float, float], ...], ...] = ()  # ほかの候補の四隅 [px]。得点の順


@dataclass
class ToneSettings:
    gamma: float | None = None  # None=自動。手で決めるときの範囲は 0.6..2.4
    black: float = 0.0  # 自動で決めた濃度範囲(hi − lo)に対する割合。-0.2..0.4
    white: float = 0.0  # 同上。-0.2..0.6


@dataclass
class FrameSettings:
    """手動の指定。サイドカーに保存する"""

    center_px: tuple[float, float] | None = None  # コマ中心のおおよその位置(元画像の座標)
    edge_offset_mm: dict[str, float] = field(default_factory=dict)  # "L","R","T","B"。decide の結果への加算
    quad_px: list[tuple[float, float]] | None = None  # 四隅。送り穴のあるフィルムでは、FAILED時だけ
    approved_edges_px: list[tuple[float, float]] | None = None  # 確定時の四辺(L,R,T,B)の中央
    approved: bool = False  # 利用者が枠を確定した
    quarter_turns: int | None = None  # 反時計回り90度の回数。None=自動。手で回したら合計の回数を入れる
    tone: ToneSettings = field(default_factory=ToneSettings)
    exclude: bool = False


@dataclass
class RollSettings:
    include_perforation: bool = False  # 全コマ共通。コマごとの例外は設けない
    mirror: bool = False
    output_dir: Path | None = None
    output_format: str = "jpeg"
    jpeg_quality: int = 94
    tiff_bit_depth: int = 16
    on_conflict: str = "suffix"
    contact_sheet: bool = False  # コンタクトシートも作る
    film_format: str = "full"  # フィルムの種類。FrameFormat.name
