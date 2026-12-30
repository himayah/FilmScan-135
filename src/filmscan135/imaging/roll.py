"""ロール値: 同じフィルムのコマに共通する、位相・コマ長・上下辺・置いた向き(設計書4.6)。"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from ..core.models import EdgeCurve, FrameAnalysis, LatticeInfo, RollValues
from . import constants as C
from .gap import roll_gap
from .lattice import wrap
from .names import split_name

log = logging.getLogger(__name__)


def lattice_ok(info: LatticeInfo) -> bool:
    """送り穴の並びが規格に合っている。合わないコマは要確認にし、ロール値の基準にもしない"""
    return info.rms_mm <= C.RMS_MAX and info.shear_deg <= C.SHEAR_MAX


def trusted_mean(edge: EdgeCurve) -> float | None:
    """上下辺の平均の位置。ロール値の計算と向きの判別に使えるほど確かでなければ None"""
    return edge.mean if edge.score >= C.ROLL_TB else None


def turned_roll(r: RollValues) -> RollValues:
    """フィルムを180度回して置いたコマでの値。位相の符号が変わり、上辺と下辺が入れ替わる"""
    phi = None if r.phi is None else -r.phi % C.PITCH
    return replace(r, phi=phi, top=C.ROW_GAP - r.bottom, bottom=C.ROW_GAP - r.top)


def misfit(r: RollValues, center: float | None, top: float | None, bottom: float | None, tb_sd: float = C.TB_SD) -> float:
    """ロール値 r との合わなさ。分からない項(None)は数えない"""
    total = 0.0
    if center is not None and r.phi is not None:
        total += min(abs(wrap(center - r.phi)) / C.PHASE_SD, C.MISFIT_MAX)
    for value, expected in ((top, r.top), (bottom, r.bottom)):
        if value is not None:
            total += min(abs(value - expected) / tb_sd, C.MISFIT_MAX)
    return total


def mixed_film(r: RollValues) -> bool:
    """別のフィルムが混ざっている疑い。警告を出すかどうかは、これで決める(9章)。

    合わないコマが分かれば r.mixed に名前が入る。基準のコマは足りるのに位相がばらばらなとき(phi が None)は、
    どのコマが別のフィルムか分からないので、r.mixed は空のまま
    """
    return bool(r.mixed) or (r.phi is None and r.n_frames >= C.ROLL_MIN)


@dataclass(frozen=True)
class _Sample:
    frame_id: str
    good: bool  # 基準にするコマ
    width: float
    center: float | None
    top: float | None
    bottom: float | None
    photo: str  # 同じフィルムと分かっているコマの組。ハーフ判では、1枚の写真に写っているコマ
    tb_sd: float

    def turned(self) -> _Sample:
        def flip(x, about):
            return None if x is None else about - x

        return replace(self, center=flip(self.center, 0), top=flip(self.bottom, C.ROW_GAP),
                       bottom=flip(self.top, C.ROW_GAP))

    def misfit(self, r: RollValues) -> float:
        return misfit(r, self.center, self.top, self.bottom, self.tb_sd)


def _sample(a: FrameAnalysis) -> _Sample:
    b = a.box0
    good = (lattice_ok(a.lattice) and min(b.left.score, b.right.score) >= C.STRONG
            and a.coarse_margin > C.ROLL_MARGIN)
    return _Sample(a.frame_id, good, b.width, b.center if good else None, trusted_mean(b.top), trusted_mean(b.bottom),
                   split_name(a.frame_id)[0], (a.format or C.FULL).tb_sd)


def _circular_median(u: list[float]) -> float:
    """位相の中央値。4.75 と 0 をつながったものとして扱う"""
    x = np.array(u)
    around = np.angle(np.exp(2j * np.pi * x / C.PITCH).mean()) / 2 / np.pi * C.PITCH
    return float((around + np.median(wrap(x - around))) % C.PITCH)


def _spread(deviations) -> float:
    """中央値からのずれの、二乗平均の平方根。コマ数が少なく、たまたまそろったときのために下限を置く"""
    return max(float(np.sqrt(np.mean(np.square(deviations)))), C.SPREAD_MIN)


def _known(samples: Sequence[_Sample], name: str) -> list[float]:
    return [x for s in samples if (x := getattr(s, name)) is not None]


def _center(samples: Sequence[_Sample], r: RollValues) -> RollValues:
    """向きをそろえたコマの中央値。標本が足りない値は r のまま"""
    centers = _known(samples, "center")
    edges = {k: float(np.median(x)) for k in ("top", "bottom") if len(x := _known(samples, k)) >= C.ROLL_MIN}
    return replace(r, phi=_circular_median(centers) if centers else r.phi, **edges)


def compute_roll(items: Sequence[FrameAnalysis]) -> RollValues:
    """1つのロールの全コマから求める。手動の指定や「書き出さない」は反映しない(4.6)。

    別のフィルムの疑いは mixed_film で調べる。
    """
    found = [a for a in items if a.box0 is not None]
    samples = [_sample(a) for a in found]
    good = [s for s in samples if s.good]
    fmt = found[0].format if found and found[0].format else C.FULL
    nominal = RollValues(None, fmt.width, *fmt.tb, len(good))
    if len(good) < C.ROLL_MIN:
        r = _center([replace(s, center=None) for s in samples], nominal)
        log.info("ロール値 基準のコマが足りない %s", r)
        return r

    def seed(s: _Sample) -> RollValues:
        edges = {k: x for k in ("top", "bottom") if (x := getattr(s, k)) is not None}
        return replace(nominal, phi=s.center % C.PITCH, **edges)

    def cost(r: RollValues) -> float:
        other = turned_roll(r)
        return sum(min(s.misfit(r), s.misfit(other)) for s in good)

    def find_turned(r: RollValues) -> list[bool]:
        """1枚の写真に写っているコマは、向きが同じ。まとめて、差の平均で決める"""
        other = turned_roll(r)
        gains: dict[str, list[float]] = {}
        for s in samples:
            gains.setdefault(s.photo, []).append(s.misfit(r) - s.misfit(other))
        return [float(np.mean(gains[s.photo])) > C.TURN_MIN for s in samples]

    r = min(map(seed, good), key=cost)
    for _ in range(C.TURN_ROUNDS):
        turned = find_turned(r)
        if sum(turned) * 2 > len(samples):  # 多い方の向きを基準にする
            r = turned_roll(r)
            turned = find_turned(r)
        aligned = [s.turned() if t else s for s, t in zip(samples, turned)]
        r = _center(aligned, r)

    offsets = np.array([wrap(s.center - r.phi) for s in aligned if s.good])
    far = tuple(s.frame_id for s, d in zip(good, offsets) if abs(d) > C.MIXED_TOL)
    q1, q3 = np.percentile(offsets, [25, 75])
    scattered = q3 - q1 > C.PHASE_IQR
    few = {k: getattr(nominal, k) for k in ("top", "bottom") if len(_known(aligned, k)) < C.ROLL_MIN}
    width = float(np.median([s.width for s in good]))
    r = replace(
        r,
        phi=None if scattered else r.phi,
        width=width,
        width_sd=_spread([s.width - width for s in good]),
        phase_sd=_spread(offsets),
        gap=roll_gap([g for a, s in zip(found, samples) if s.good for g in a.gaps]),
        turned=tuple(s.frame_id for s, t in zip(samples, turned) if t and (s.good or fmt != C.FULL)),
        mixed=far if len(far) >= C.MIXED_MIN and not scattered else (),
        **few,
    )
    log.info("ロール値 %s", r)
    return r
