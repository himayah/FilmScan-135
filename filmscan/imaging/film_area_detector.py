"""フィルム領域検出モジュール（詳細設計書 5.2節）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from filmscan.core.models import Point, QuadCorners

#: 初期値（要調整）。detect_film_area()内の各しきい値は実機テスト画像で較正する。
_IMAGE_AREA_MIN_RATIO = 0.05
_APPROX_EPSILON_RATIO = 0.02

#: ストリップ左右端（パーフォレーション列を含むフィルム全幅）検出用の作業解像度上限。
_STRIP_EDGE_MAX_DIMENSION = 1200
#: cv2.HoughLinesの投票数しきい値を、作業解像度の高さに対する比率として段階的に
#: 緩めながら試す。被写体のコントラストや傾き量により最適値が画像ごとに異なるため、
#: 最初に見つかった（最も厳格な）しきい値での結果を採用する。
_HOUGH_VOTE_RATIOS = (0.35, 0.28, 0.22, 0.18, 0.14, 0.10)
#: ストリップ左右端は、画像中央から見て左右それぞれこの割合の領域内にあるとみなす。
_STRIP_EDGE_SEARCH_MARGIN = 0.42
#: 左右端候補が近傍（ストリップ幅に対してこの割合未満の差）であれば同一の物理的な
#: 端とみなして1つにまとめる。
_STRIP_EDGE_CLUSTER_RATIO = 0.02
#: コマ間の区切り（パーフォレーションの外側、未露光のフィルムベース部分）を探す際、
#: ストリップ幅の左右この割合を除外する（パーフォレーション列・レベル部分を除外し、
#: 実際に露光された画像領域に近い中央部分のみを行プロファイルの対象とするため）。
_CONTENT_INSET_RATIO = 0.22
#: 行プロファイル（明るさ・テクスチャ量）のうち、コマの区切り（未露光部分）らしい
#: 行を判定するzスコアのしきい値。
_DIVIDER_SCORE_THRESHOLD = 1.2
#: コマ候補として採用する最小の高さ（画像全体の高さに対する比率）。これより低い
#:候補は、ノイズによる誤検出の区切りの可能性が高いため除外する。
_MIN_FRAME_HEIGHT_RATIO = 0.12


@dataclass(frozen=True)
class DetectionResult:
    film_area: Optional[QuadCorners]
    image_area: Optional[QuadCorners]
    confidence: float  # 0.0〜1.0。0.0は検出失敗を表す


def detect_film_area(pixels: np.ndarray) -> DetectionResult:
    """pixelsは5.1.2節の方式でfloat32・値域[0,1]に正規化済みであることを前提とする。

    【実装時の変更】当初（版数1.0〜1.4）は、撮影画像全体から単一の閉じた四角形を
    探す方式（二値化＋輪郭検出）を採用していたが、実機の撮影画像（ライトボックス上の
    フィルムを、1コマ分またはその前後のコマが部分的に写り込む形で撮影したもの）で
    精度を検証したところ、画像領域（1コマ分）の検出成功率が21枚中4枚（19%）に
    留まり、しかもその4枚も実際にはコマ内部の被写体の明暗パターンを誤検出していた
    （論点D6、12章参照）。これは、フィルムストリップが撮影画像の上下いっぱいに写り、
    隣接コマが部分的に写り込む・ストリップがわずかに傾いて撮影される、という実際の
    撮影スタイルに、「背景から孤立した1つの閉じた四角形を探す」という前提が合って
    いなかったためである。

    版数1.5より、フィルムの物理的な構造（パーフォレーション列の並びが作る、
    ほぼ直線のフィルム両端と、コマとコマの間にある未露光部分＝区切り）に基づく
    構造ベースの検出に変更した：
    1. ``_detect_strip_edges()``：画像全体に対しCanny＋Hough変換を用い、画像中央の
       被写体内部のエッジに惑わされないよう中央部分を除外した上で、ほぼ鉛直な
       直線としてフィルムストリップの左右端（傾きを含む）を検出する。
    2. ``_find_frame_band()``：検出したストリップ内側（パーフォレーション列を除いた
       中央部分）の行ごとの明るさ・テクスチャ量を調べ、「明るく（未露光のため）
       かつ平坦な（被写体がないため）」行をコマの区切りとみなし、画像中央に最も
       近い1コマ分の上下範囲を選ぶ。
    3. 選んだ範囲とストリップ左右端から「フィルム領域」の四隅を定め、その内側で
       従来どおりの二値化＋輪郭検出（``_find_best_quad()``）を行い、「画像領域」
       （実際に露出された範囲）を絞り込む。this は 1 コマ分に範囲が絞られているため、
       従来方式がそのまま機能する。
    """
    gray_u8_full = _to_working_gray_u8(pixels)
    h_full, w_full = gray_u8_full.shape

    strip_edges = _detect_strip_edges(gray_u8_full)
    if strip_edges is None:
        return DetectionResult(film_area=None, image_area=None, confidence=0.0)
    left_a, left_b, right_a, right_b = strip_edges

    band = _find_frame_band(gray_u8_full, left_a, left_b, right_a, right_b)
    if band is None:
        return DetectionResult(film_area=None, image_area=None, confidence=0.0)
    y0, y1, bounded_top, bounded_bottom = band

    film_quad = np.array(
        [
            [left_a * y0 + left_b, y0],
            [right_a * y0 + right_b, y0],
            [right_a * y1 + right_b, y1],
            [left_a * y1 + left_b, y1],
        ],
        dtype=np.float64,
    )
    film_quad = _clip_quad_to_bounds(film_quad, w_full, h_full)

    blurred_full = cv2.GaussianBlur(gray_u8_full, (5, 5), 0)
    total_area = float(h_full * w_full)

    # フィルム領域が台形歪みや回転で軸並行でない場合、そのバウンディングボックスは
    # 四角形そのものより大きくなり、四隅には背景（第三の明るさクラス）が入り込む。
    # これを放置するとOtsu二値化が三値混在で破綻するため、矩形マスクの外側を
    # フィルム領域自体の明るさで塗りつぶし、二値化対象を実質的に二クラスへ戻す。
    masked = _mask_outside_quad(blurred_full, film_quad)

    x, y, bw, bh = cv2.boundingRect(film_quad.astype(np.int32))
    x, y = max(x, 0), max(y, 0)
    # バウンディングボックスの縁は背景とフィルム領域の明暗境界線のすぐ上に乗るため、
    # ガウシアンぼかしの影響で縁の数ピクセルが背景の明るさと混じり、画像領域の探索を
    # 誤らせることがある。探索範囲を内側に少し縮め、この汚染された縁を除外する。
    margin = max(3, int(0.03 * min(bw, bh))) if bw > 0 and bh > 0 else 0
    x, y = x + margin, y + margin
    bw, bh = max(1, bw - 2 * margin), max(1, bh - 2 * margin)
    sub = masked[y : y + bh, x : x + bw]
    # 画像領域はフィルム領域の内側にある、フィルム領域自体よりひとまわり小さい矩形の
    # はずである。ここでmax_local_area_ratioを厳しめに設定し、フィルム領域の輪郭
    # （バウンディングボックスとほぼ一致する枠）自体を再検出してしまうことを防ぐ。
    image_quad, image_err = _find_best_quad(
        sub,
        total_area,
        _IMAGE_AREA_MIN_RATIO,
        offset=(x, y),
        max_local_area_ratio=0.90,
    )
    if image_quad is not None and not _is_plausible_image_quad(image_quad, film_quad):
        # 被写体のコントラストが強い部分（木の枝・水面の反射等）の輪郭を、露出部分の
        # 境界と誤認することがある（細長い・極端に小さい等、形状が不自然な四角形に
        # なりやすい）。フィルム領域に対して明らかに不自然な形状の場合は採用しない。
        image_quad = None
    image_is_estimated = image_quad is None
    if image_is_estimated:
        # 実写真では、露出部分とパーフォレーション外側の間に二値化で検出できるほど
        # 明瞭な境界線がないことが多く（コマの内容がパーフォレーションのすぐ内側まで
        # 達している場合等）、上記の輪郭検出が見つからないことがある。その場合も
        # 画像領域を空にはせず、フィルム領域を行プロファイル算出時と同じ比率
        # （_CONTENT_INSET_RATIO）で内側に寄せた矩形を暫定値として与える。
        # ユーザーは手動（四隅ドラッグ）で微調整できる（7.3節）。
        image_quad = _inset_quad_horizontally(film_quad, _CONTENT_INSET_RATIO)
    image_quad = _clip_quad_to_bounds(image_quad, w_full, h_full)

    confidence = _compute_confidence(bounded_top, bounded_bottom, image_is_estimated, image_err)

    return DetectionResult(
        film_area=_quad_to_corners(film_quad),
        image_area=_quad_to_corners(image_quad),
        confidence=confidence,
    )


def _detect_strip_edges(
    gray_u8_full: np.ndarray,
) -> Optional[tuple[float, float, float, float]]:
    """フィルムストリップの左右端を、ほぼ鉛直な直線としてHough変換で検出する。

    戻り値は ``(left_a, left_b, right_a, right_b)`` で、元画像座標系における
    左端のx座標は ``left_a * y + left_b``、右端は ``right_a * y + right_b``
    （yは元画像の行番号）として求まる。検出できない場合は ``None``。
    """
    h_full, w_full = gray_u8_full.shape
    scale = _STRIP_EDGE_MAX_DIMENSION / max(h_full, w_full)
    if scale < 1.0:
        small = cv2.resize(
            gray_u8_full,
            (max(1, round(w_full * scale)), max(1, round(h_full * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        scale = 1.0
        small = gray_u8_full
    sh, sw = small.shape

    blurred = cv2.GaussianBlur(small, (5, 5), 0)
    edge_map = cv2.Canny(blurred, 25, 80)
    # 被写体内部の強いエッジがストリップ端より多くの投票を集めて誤検出の原因と
    # なることがあるため、中央部分（被写体が写り得る範囲）を除外する。
    content_mask = np.ones_like(edge_map)
    margin = _STRIP_EDGE_SEARCH_MARGIN
    content_mask[:, int(sw * margin) : int(sw * (1 - margin))] = 0
    edge_map = cv2.bitwise_and(edge_map, edge_map, mask=content_mask)

    for vote_ratio in _HOUGH_VOTE_RATIOS:
        lines = cv2.HoughLines(edge_map, 1, np.pi / 720, threshold=max(1, int(sh * vote_ratio)))
        found = _pick_left_right_lines(lines, sh, sw)
        if found is not None:
            left_x0, left_xh, right_x0, right_xh = found
            left_a = (left_xh - left_x0) / sh / scale
            left_b = left_x0 / scale
            right_a = (right_xh - right_x0) / sh / scale
            right_b = right_x0 / scale
            return left_a, left_b, right_a, right_b
    return None


def _pick_left_right_lines(
    lines: Optional[np.ndarray], sh: int, sw: int
) -> Optional[tuple[float, float, float, float]]:
    """cv2.HoughLines()の結果（rho, theta）から、ほぼ鉛直な直線のうち画像左寄り・
    右寄りにそれぞれ1本ずつ（同一の物理的な端が複数本検出された場合はその平均）を
    選び、各直線の y=0 ・ y=sh における x 座標を返す。"""
    if lines is None:
        return None

    candidates = []  # (x_at_0, x_at_h)
    for rho, theta in lines.reshape(-1, 2):
        # cos(theta) < 0 の場合、同じ直線を反対向きの法線で表しているため正規化する。
        if np.cos(theta) < 0:
            rho, theta = -rho, theta - np.pi
        if abs(theta) > np.radians(20):
            continue
        x_at_0 = rho / np.cos(theta)
        x_at_h = (rho - sh * np.sin(theta)) / np.cos(theta)
        candidates.append((x_at_0, x_at_h))

    if not candidates:
        return None

    mids = [(a + b) / 2 for a, b in candidates]
    order = np.argsort(mids)
    candidates = [candidates[i] for i in order]
    mids = [mids[i] for i in order]

    clusters: list[list[tuple[float, float]]] = []
    current = [candidates[0]]
    for i in range(1, len(candidates)):
        if mids[i] - mids[i - 1] < sw * _STRIP_EDGE_CLUSTER_RATIO:
            current.append(candidates[i])
        else:
            clusters.append(current)
            current = [candidates[i]]
    clusters.append(current)

    cluster_mid = [float(np.mean([(a + b) / 2 for a, b in c])) for c in clusters]
    left_candidates = [
        (m, c) for m, c in zip(cluster_mid, clusters) if m < sw * _STRIP_EDGE_SEARCH_MARGIN
    ]
    right_candidates = [
        (m, c) for m, c in zip(cluster_mid, clusters) if m > sw * (1 - _STRIP_EDGE_SEARCH_MARGIN)
    ]
    if not left_candidates or not right_candidates:
        return None
    # 「フィルム領域」は露出部分より一回り外側（パーフォレーション・フィルム端を
    # 含む全幅）であるため、左右それぞれ最も外側（左は最小x、右は最大x）の
    # クラスタを採用する。画像領域の内側の輪郭（被写体とフィルムベースの境界）が
    # 同じ側に別クラスタとして検出されても、それより外側にある本来のフィルム端を
    # 優先して選ぶ。
    left_candidates.sort(key=lambda mc: mc[0])
    right_candidates.sort(key=lambda mc: -mc[0])
    left_cluster = left_candidates[0][1]
    right_cluster = right_candidates[0][1]

    left_x0 = float(np.mean([c[0] for c in left_cluster]))
    left_xh = float(np.mean([c[1] for c in left_cluster]))
    right_x0 = float(np.mean([c[0] for c in right_cluster]))
    right_xh = float(np.mean([c[1] for c in right_cluster]))
    return left_x0, left_xh, right_x0, right_xh


def _find_frame_band(
    gray_u8_full: np.ndarray,
    left_a: float,
    left_b: float,
    right_a: float,
    right_b: float,
) -> Optional[tuple[int, int, bool, bool]]:
    """ストリップ内側の行ごとの明るさ・テクスチャ量から、コマとコマの区切り
    （未露光部分：明るく、かつ被写体がないため平坦）を探し、画像中央に最も近い
    1コマ分の上下範囲 ``(y0, y1, bounded_top, bounded_bottom)`` を返す。
    ``bounded_top``／``bounded_bottom`` は、その境界が実際に検出された区切りで
    あるか（Trueの場合）、画像の端で切れているため確証がないか（Falseの場合）を表す。
    区切りが1つも見つからない場合は画像全体を1コマ分とみなす。"""
    h, w = gray_u8_full.shape

    row_mean = np.zeros(h)
    row_std = np.zeros(h)
    row_valid = np.zeros(h, dtype=bool)
    for y in range(h):
        lx = left_a * y + left_b
        rx = right_a * y + right_b
        strip_w = rx - lx
        if strip_w <= 10:
            continue
        x0 = int(lx + strip_w * _CONTENT_INSET_RATIO)
        x1 = int(rx - strip_w * _CONTENT_INSET_RATIO)
        x0, x1 = max(0, x0), min(w, x1)
        if x1 <= x0:
            continue
        seg = gray_u8_full[y, x0:x1].astype(np.float64)
        row_mean[y] = seg.mean()
        row_std[y] = seg.std()
        row_valid[y] = True

    if not row_valid.any():
        return None

    smooth_k = max(5, h // 400)
    kernel = np.ones(smooth_k) / smooth_k
    row_mean_s = np.convolve(row_mean, kernel, mode="same")
    row_std_s = np.convolve(row_std, kernel, mode="same")

    mean_med = float(np.median(row_mean_s[row_valid]))
    std_med = float(np.median(row_std_s[row_valid]))
    mean_mad = float(np.median(np.abs(row_mean_s[row_valid] - mean_med))) + 1e-6
    std_mad_raw = float(np.median(np.abs(row_std_s[row_valid] - std_med)))

    # 区切りらしさのスコア：周囲より明るく（brightness_z）、かつ周囲より平坦
    # （texture_z）であるほど高くなる。両方を満たして初めて区切りとみなすため、
    # 小さい方（min）を採用する。ただし、画素値が一様に塗られた画像（粒状ノイズの
    # ない合成テスト画像等）では、どの行もテクスチャ量（標準偏差）が同じ値
    # （多くの場合0）になり、std_mad_rawがほぼ0になってzスコアが無意味な値に
    # 発散する。この場合はテクスチャによる判定を諦め、明るさのみで判定する。
    if std_mad_raw < 1.0:
        divider_score = brightness_z = (row_mean_s - mean_med) / mean_mad
    else:
        brightness_z = (row_mean_s - mean_med) / mean_mad
        texture_z = (std_med - row_std_s) / std_mad_raw
        divider_score = np.minimum(brightness_z, texture_z)
    is_divider = (divider_score > _DIVIDER_SCORE_THRESHOLD) & row_valid

    bands: list[tuple[int, int]] = []
    band_start: Optional[int] = None
    for y in range(h):
        if is_divider[y] and band_start is None:
            band_start = y
        elif not is_divider[y] and band_start is not None:
            bands.append((band_start, y))
            band_start = None
    if band_start is not None:
        bands.append((band_start, h))

    min_band_h = h * 0.01
    bands = [b for b in bands if (b[1] - b[0]) >= min_band_h]

    # バンドの間・前後にできる「コマ候補」を、バンド自体の端（中心ではない）で区切る。
    # こうすることで、バンドが画像の外枠（撮影画像の端、未露光部分ではない背景）を
    # 表す場合にも、実際のフィルム内容の境界とちょうど一致する。
    segment_starts = [0] + [b[1] for b in bands]
    segment_ends = [b[0] for b in bands] + [h]
    bounded_before = [False] + [True] * len(bands)
    bounded_after = [True] * len(bands) + [False]

    best: Optional[tuple[float, int, int, bool, bool]] = None
    for y0, y1, bt, bb in zip(segment_starts, segment_ends, bounded_before, bounded_after):
        height = y1 - y0
        if height < h * _MIN_FRAME_HEIGHT_RATIO:
            continue
        center = (y0 + y1) / 2
        center_dist_norm = abs(center - h / 2) / h
        bound_bonus = (1.0 if bt else 0.0) + (1.0 if bb else 0.0)
        score = bound_bonus - center_dist_norm
        if best is None or score > best[0]:
            best = (score, y0, y1, bt, bb)

    if best is None:
        return None
    _, y0, y1, bt, bb = best
    return y0, y1, bt, bb


#: 画像領域の輪郭検出結果をそのまま採用してよいとみなす、フィルム領域に対する
#: バウンディングボックスの幅・高さの最小比率。これを下回る場合、細長い・小さすぎる
#: などの不自然な形状として採用しない（被写体内部の局所的なエッジの誤検出対策）。
_IMAGE_QUAD_MIN_BBOX_RATIO = 0.35


def _is_plausible_image_quad(image_quad: np.ndarray, film_quad: np.ndarray) -> bool:
    _, _, img_w, img_h = cv2.boundingRect(image_quad.astype(np.int32))
    _, _, film_w, film_h = cv2.boundingRect(film_quad.astype(np.int32))
    if film_w <= 0 or film_h <= 0:
        return False
    return (
        img_w / film_w >= _IMAGE_QUAD_MIN_BBOX_RATIO
        and img_h / film_h >= _IMAGE_QUAD_MIN_BBOX_RATIO
    )


def _inset_quad_horizontally(quad: np.ndarray, ratio: float) -> np.ndarray:
    """quad（[左上,右上,右下,左下]の順）の上辺・下辺それぞれの幅のratio分だけ、
    左右の点を内側へ寄せた矩形を返す。"""
    top_left, top_right, bottom_right, bottom_left = quad
    top_width = top_right[0] - top_left[0]
    bottom_width = bottom_right[0] - bottom_left[0]
    return np.array(
        [
            [top_left[0] + top_width * ratio, top_left[1]],
            [top_right[0] - top_width * ratio, top_right[1]],
            [bottom_right[0] - bottom_width * ratio, bottom_right[1]],
            [bottom_left[0] + bottom_width * ratio, bottom_left[1]],
        ],
        dtype=np.float64,
    )


def _clip_quad_to_bounds(quad: np.ndarray, width: int, height: int) -> np.ndarray:
    """四隅座標を[0, width-1] x [0, height-1]の範囲にクランプする。"""
    clipped = quad.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0, width - 1)
    clipped[:, 1] = np.clip(clipped[:, 1], 0, height - 1)
    return clipped


def _mask_outside_quad(gray: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """quadの外側の画素を、quad境界近傍（＝フィルム領域自身）の中央値で塗りつぶす。
    quadが軸並行でない場合に、そのバウンディングボックスの四隅に紛れ込む背景を
    除去し、画像領域探索時の二値化が三クラス混在で破綻しないようにする。"""
    h, w = gray.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)

    erode_size = max(3, int(0.02 * min(h, w)))
    kernel = np.ones((erode_size, erode_size), dtype=np.uint8)
    inner_mask = cv2.erode(mask, kernel)
    ring_mask = cv2.bitwise_and(mask, cv2.bitwise_not(inner_mask))

    ring_pixels = gray[ring_mask > 0]
    fill_value = int(np.median(ring_pixels)) if ring_pixels.size > 0 else int(np.median(gray))

    result = gray.copy()
    result[mask == 0] = fill_value
    return result


def _to_working_gray_u8(pixels: np.ndarray) -> np.ndarray:
    """検出処理専用の作業用画像を作る。最終的な画素データの書き換えには使用しない。
    pixelsはパイプライン全体の前提(5.1.2節)により常にfloat32のため、ここでの
    astype(np.float32)は不要な複製になる。呼び出し側の前提が崩れていないかは
    cv2.cvtColor自体がdtype不一致時に例外を送出することで検出できる。"""
    gray_float = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    gray_u8 = cv2.normalize(gray_float, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray_u8


def _find_best_quad(
    gray: np.ndarray,
    total_area: float,
    min_area_ratio: float,
    offset: tuple[int, int] = (0, 0),
    max_local_area_ratio: float = 0.98,
) -> tuple[Optional[np.ndarray], Optional[float]]:
    """大津の二値化を両極性（通常／反転）で試し、最も妥当な四角形輪郭を採用する。

    撮影対象（画像領域）が背景（フィルムベース）の透過光より明るいか暗いかは一律に
    決め打ちできない（基本設計書4.5節「写真内の色や明るさは任意である」）ため、
    両方の極性で輪郭を探索し、スコアが最も高いものを採用する。

    ``max_local_area_ratio`` は、探索対象の ``gray`` 自身の面積に対する上限であり、
    サブ画像内で探索する場合（画像領域の探索等）に、サブ画像の外枠そのものを
    再検出してしまうことを防ぐために用いる。
    """
    h, w = gray.shape
    if h == 0 or w == 0:
        return None, None
    local_area = float(h * w)
    center = np.array([w / 2.0 + offset[0], h / 2.0 + offset[1]])

    best_pts: Optional[np.ndarray] = None
    best_score = -1.0
    best_err_ratio: Optional[float] = None

    for polarity in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        _, binary = cv2.threshold(gray, 0, 255, polarity + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < total_area * min_area_ratio or area > local_area * max_local_area_ratio:
                continue

            peri = cv2.arcLength(contour, True)
            if peri <= 0:
                continue

            approx = cv2.approxPolyDP(contour, _APPROX_EPSILON_RATIO * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue

            approx_area = cv2.contourArea(approx)
            if approx_area <= 0:
                continue

            pts_local = approx.reshape(4, 2).astype(np.float64)
            pts_global = pts_local + np.array(offset, dtype=np.float64)

            err_ratio = abs(approx_area - area) / area
            centroid = pts_global.mean(axis=0)
            center_dist_norm = float(np.linalg.norm(centroid - center)) / max(w, h)
            area_ratio = area / total_area

            score = area_ratio - center_dist_norm - err_ratio
            if score > best_score:
                best_score = score
                best_pts = pts_global
                best_err_ratio = err_ratio

    return best_pts, best_err_ratio


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """4点を左上・右上・右下・左下の順に並べ替える。"""
    s = pts.sum(axis=1)
    d = pts[:, 0] - pts[:, 1]
    top_left = pts[np.argmin(s)]
    bottom_right = pts[np.argmax(s)]
    top_right = pts[np.argmax(d)]
    bottom_left = pts[np.argmin(d)]
    return np.stack([top_left, top_right, bottom_right, bottom_left])


def _quad_to_corners(pts: np.ndarray) -> QuadCorners:
    ordered = _order_corners(pts)
    return QuadCorners(
        top_left=Point(float(ordered[0][0]), float(ordered[0][1])),
        top_right=Point(float(ordered[1][0]), float(ordered[1][1])),
        bottom_right=Point(float(ordered[2][0]), float(ordered[2][1])),
        bottom_left=Point(float(ordered[3][0]), float(ordered[3][1])),
    )


def _compute_confidence(
    bounded_top: bool,
    bounded_bottom: bool,
    image_is_estimated: bool,
    image_err: Optional[float],
) -> float:
    """フィルム領域（コマの上下範囲）の境界が実際に検出された区切りであるかどうかと、
    画像領域の輪郭近似誤差（輪郭検出できず幾何学的な推定値で代用した場合は固定の
    控えめな値）から、総合的な検出信頼度を求める。"""
    bound_score = (0.5 if bounded_top else 0.0) + (0.5 if bounded_bottom else 0.0)
    if image_is_estimated:
        image_score = 0.5
    else:
        image_score = max(0.0, 1.0 - (image_err or 0.0))
    return float(0.5 * bound_score + 0.5 * image_score)
