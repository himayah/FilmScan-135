"""フィルム領域検出モジュール（詳細設計書 5.2節）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from filmscan.core.models import Point, QuadCorners

#: 初期値（要調整）。detect_film_area()内の各しきい値は実機テスト画像で較正する。
_FILM_AREA_MIN_RATIO = 0.10
_FILM_AREA_MAX_RATIO = 0.98
_IMAGE_AREA_MIN_RATIO = 0.05
_APPROX_EPSILON_RATIO = 0.02
#: 検出処理の作業解像度の上限（初期値・要調整）。輪郭検出の判定精度は解像度に
#: ほとんど依存しないため、大判スキャン画像ではこのサイズへ縮小してから検出し、
#: 結果の四隅座標のみを元の解像度へスケールし直すことで、無駄なCPU消費を避ける。
_DETECTION_MAX_DIMENSION = 1600


@dataclass(frozen=True)
class DetectionResult:
    film_area: Optional[QuadCorners]
    image_area: Optional[QuadCorners]
    confidence: float  # 0.0〜1.0。0.0は検出失敗を表す


def detect_film_area(pixels: np.ndarray) -> DetectionResult:
    """pixelsは5.1.2節の方式でfloat32・値域[0,1]に正規化済みであることを前提とする。"""
    gray_u8_full = _to_working_gray_u8(pixels)
    h_full, w_full = gray_u8_full.shape

    scale = _DETECTION_MAX_DIMENSION / max(h_full, w_full)
    if scale < 1.0:
        gray_u8 = cv2.resize(
            gray_u8_full,
            (max(1, round(w_full * scale)), max(1, round(h_full * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        scale = 1.0
        gray_u8 = gray_u8_full

    blurred = cv2.GaussianBlur(gray_u8, (5, 5), 0)

    h, w = gray_u8.shape
    total_area = float(h * w)

    film_quad, film_err = _find_best_quad(
        blurred, total_area, _FILM_AREA_MIN_RATIO, max_local_area_ratio=_FILM_AREA_MAX_RATIO
    )

    if film_quad is not None:
        # フィルム領域が台形歪みや回転で軸並行でない場合、そのバウンディングボックスは
        # 四角形そのものより大きくなり、四隅には背景（第三の明るさクラス）が入り込む。
        # これを放置するとOtsu二値化が三値混在で破綻するため、矩形マスクの外側を
        # フィルム領域自体の明るさで塗りつぶし、二値化対象を実質的に二クラスへ戻す。
        masked = _mask_outside_quad(blurred, film_quad)

        x, y, bw, bh = cv2.boundingRect(film_quad.astype(np.int32))
        x, y = max(x, 0), max(y, 0)
        # バウンディングボックスの縁は背景とフィルム領域の明暗境界線のすぐ上に乗るため、
        # ガウシアンぼかしの影響で縁の数ピクセルが背景の明るさと混じり、画像領域の探索を
        # 誤らせることがある。探索範囲を内側に少し縮め、この汚染された縁を除外する。
        margin = max(3, int(0.03 * min(bw, bh)))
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
    else:
        image_quad, image_err = _find_best_quad(
            blurred, total_area, _IMAGE_AREA_MIN_RATIO, max_local_area_ratio=_FILM_AREA_MAX_RATIO
        )

    confidence = _compute_confidence(film_quad, image_quad, film_err, image_err)

    if scale != 1.0:
        # 縮小した作業解像度上で見つけた座標を、元の解像度へスケールし直す。
        if film_quad is not None:
            film_quad = film_quad / scale
        if image_quad is not None:
            image_quad = image_quad / scale

    # cv2.approxPolyDP()の近似誤差や縮小探索のスケール変換により、四隅座標が
    # 元画像のごくわずかに外側（例：x=-0.4やx=width+0.6）にはみ出すことがある。
    # GUI層（7.3節）で表示する台形が画像からはみ出さないよう、ここで元画像の
    # 範囲内にクランプしておく。
    if film_quad is not None:
        film_quad = _clip_quad_to_bounds(film_quad, w_full, h_full)
    if image_quad is not None:
        image_quad = _clip_quad_to_bounds(image_quad, w_full, h_full)

    return DetectionResult(
        film_area=_quad_to_corners(film_quad) if film_quad is not None else None,
        image_area=_quad_to_corners(image_quad) if image_quad is not None else None,
        confidence=confidence,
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
    max_local_area_ratio: float = _FILM_AREA_MAX_RATIO,
) -> tuple[Optional[np.ndarray], Optional[float]]:
    """大津の二値化を両極性（通常／反転）で試し、最も妥当な四角形輪郭を採用する。

    撮影対象（フィルム領域・画像領域）が背景の透過光より明るいか暗いかは一律に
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
    film_quad: Optional[np.ndarray],
    image_quad: Optional[np.ndarray],
    film_err: Optional[float],
    image_err: Optional[float],
) -> float:
    if film_quad is None and image_quad is None:
        return 0.0
    scores = []
    if film_quad is not None:
        scores.append(max(0.0, 1.0 - (film_err or 0.0)))
    if image_quad is not None:
        scores.append(max(0.0, 1.0 - (image_err or 0.0)))
    return float(np.mean(scores)) if scores else 0.0
