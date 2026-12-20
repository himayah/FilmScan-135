"""画像読み込みモジュール（詳細設計書 5.1節）。

実装時に判明した追加の制約（詳細設計書5.1節の前提の修正が必要な点）:
Pillowの"RGB"モードは内部的に8ビット/チャンネル固定であるため、16ビット/チャンネルの
PNG・TIFF画像を``PIL.Image.open()``で開くと、例外を出さずに静かに8ビットへ変換されてしまう
（基本設計書4.2節「8ビットを超える色情報を持つ画像について、読み込み時に不要に8ビットへ
変換しない」という要件に反する）。そのため、PNG・TIFFの画素データはOpenCVの
``cv2.imread(..., cv2.IMREAD_UNCHANGED)`` で読み込み、ビット深度を保持する。
ICCプロファイル・EXIF情報の取得にはPillowを引き続き利用する（OpenCVはこれらを
扱わないため）。JPEGは常に8ビットであるため、従来どおりPillowで読み込む。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from filmscan.core.exceptions import ImageLoadError, UnsupportedFormatError
from filmscan.imaging.common import LoadedImage, apply_exif_orientation, normalize_to_float01

__all__ = [
    "LoadedImage",
    "normalize_to_float01",
    "load_image",
    "check_image_readable",
    "SUPPORTED_EXTENSIONS",
]

_JPEG_EXTENSIONS = {".jpg", ".jpeg"}
_HIGH_BIT_DEPTH_RASTER_EXTENSIONS = {".png", ".tif", ".tiff"}
_HEIF_EXTENSIONS = {".heic", ".heif"}

# フォルダ指定での読み込み（app_logic.project.ProjectController.find_images_in_folder）が
# 対応拡張子をフィルタする際に参照する公開定数。
SUPPORTED_EXTENSIONS = frozenset(
    _JPEG_EXTENSIONS | _HIGH_BIT_DEPTH_RASTER_EXTENSIONS | _HEIF_EXTENSIONS
)


def check_image_readable(path: Path) -> None:
    """ファイル一覧への追加時（ProjectController.load_images()）に使う軽量な検証。

    画素データのフルデコード・float32変換は行わず、ファイルが開ける有効な画像か
    どうかのみを確認する。load_images()はユーザーが選択するまで画素データを
    必要としないため、ここでload_image()と同じフルデコードを行うと、
    open_session()時の読み込みと合わせて同じ画像を二重にデコードすることになり、
    大判画像を多数含むフォルダでは読み込み時間が実質2倍になってしまう。
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if not path.exists():
        raise ImageLoadError(f"ファイルが見つかりません: {path}")

    try:
        if suffix in _HEIF_EXTENSIONS:
            import pillow_heif

            pillow_heif.open_heif(str(path), convert_hdr_to_8bit=False)
        elif suffix in _JPEG_EXTENSIONS or suffix in _HIGH_BIT_DEPTH_RASTER_EXTENSIONS:
            with Image.open(path) as img:
                img.verify()
        else:
            raise UnsupportedFormatError(f"未対応の形式です: {path.suffix}")
    except (ImageLoadError, UnsupportedFormatError):
        raise
    except Exception as exc:  # noqa: BLE001 - 想定外のデコード例外を統一例外に変換する
        raise ImageLoadError(f"画像の読み込みに失敗しました: {path} ({exc})") from exc


def load_image(path: Path) -> LoadedImage:
    path = Path(path)
    suffix = path.suffix.lower()

    if not path.exists():
        raise ImageLoadError(f"ファイルが見つかりません: {path}")

    try:
        if suffix in _HEIF_EXTENSIONS:
            from filmscan.imaging.heif_support import load_heif_image

            return load_heif_image(path)
        if suffix in _JPEG_EXTENSIONS:
            return _load_jpeg(path)
        if suffix in _HIGH_BIT_DEPTH_RASTER_EXTENSIONS:
            return _load_png_or_tiff(path)
    except ImageLoadError:
        raise
    except Exception as exc:  # noqa: BLE001 - 想定外のデコード例外を統一例外に変換する
        raise ImageLoadError(f"画像の読み込みに失敗しました: {path} ({exc})") from exc

    raise UnsupportedFormatError(f"未対応の形式です: {path.suffix}")


def _load_jpeg(path: Path) -> LoadedImage:
    stat = path.stat()
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        icc_profile = img.info.get("icc_profile")
        array = np.asarray(img.convert("RGB"))

    pixels = normalize_to_float01(array, 8)

    return LoadedImage(
        pixels=pixels,
        bit_depth=8,
        color_space="sRGB",
        icc_profile=icc_profile,
        has_hdr_gain_map=False,
        source_path=path,
        file_size_bytes=stat.st_size,
        file_mtime=stat.st_mtime,
    )


def _load_png_or_tiff(path: Path) -> LoadedImage:
    stat = path.stat()

    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise ImageLoadError(f"画像の読み込みに失敗しました: {path}")

    if bgr.ndim == 2:
        array = cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
    elif bgr.shape[-1] == 4:
        array = cv2.cvtColor(bgr, cv2.COLOR_BGRA2RGB)
    else:
        array = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if array.dtype == np.uint16:
        bit_depth = 16
    else:
        bit_depth = 8
        array = array.astype(np.uint8)

    icc_profile = None
    exif_bytes = None
    try:
        with Image.open(path) as img:
            icc_profile = img.info.get("icc_profile")
            exif_bytes = img.info.get("exif")
    except Exception:  # noqa: BLE001 - メタ情報取得の失敗は致命的ではない
        pass

    array = apply_exif_orientation(array, exif_bytes)

    pixels = normalize_to_float01(array, bit_depth)

    return LoadedImage(
        pixels=pixels,
        bit_depth=bit_depth,
        color_space="sRGB",
        icc_profile=icc_profile,
        has_hdr_gain_map=False,
        source_path=path,
        file_size_bytes=stat.st_size,
        file_mtime=stat.st_mtime,
    )
