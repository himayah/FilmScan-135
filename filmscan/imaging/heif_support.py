"""HEIC/HEIF読み込みの補助処理（詳細設計書 5.1.1節）。

対応するpillow-heifのバージョンでの調査結果（詳細設計書 第10章）:
- ``open_heif(path, convert_hdr_to_8bit=False)`` で、ベース画像の10/12/16ビット画素情報を
  8ビットに丸めずに取得できる。実際のビット深度は ``HeifFile.info["bit_depth"]`` で得られる。
- HDRゲインマップ等の補助画像(aux image)の有無は ``HeifFile.info["aux"]`` （
  ``options.AUX_IMAGES`` が有効な場合のみ存在する）から検出を試みる。ゲインマップ自体の
  デコード・適用は初期バージョンでは行わない（基本設計書 論点5、詳細設計書 第10章）。

実装時に判明した追加の制約（詳細設計書5.1.1節の前提の修正が必要な点）:
Pillowは16ビット3チャンネル（RGB）画像を内部表現として扱えないため、10/12/16ビットの
カラーHEIC画像に対して``HeifFile.to_pillow()``を呼ぶと
``ValueError: unrecognized image mode``で失敗する。8ビットに丸めない要件
（基本設計書4.2節）を満たすため、Pillowの``to_pillow()``が失敗する場合は、
``numpy.asarray(heif_file)``（pillow-heifが提供する`__array_interface__`経由）で
直接ビット深度を保ったまま画素データを取得し、EXIF方向補正も手動で適用する。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pillow_heif
from PIL import ImageOps

from filmscan.core.exceptions import HeifDecodeError
from filmscan.imaging.common import LoadedImage, apply_exif_orientation, normalize_to_float01


def load_heif_image(path: Path) -> LoadedImage:
    stat = path.stat()
    try:
        heif_file = pillow_heif.open_heif(str(path), convert_hdr_to_8bit=False)
    except Exception as exc:  # noqa: BLE001
        raise HeifDecodeError(f"HEIC/HEIFのデコードに失敗しました: {path} ({exc})") from exc

    bit_depth = int(heif_file.info.get("bit_depth", 8))
    icc_profile = heif_file.info.get("icc_profile")
    has_hdr_gain_map = bool(heif_file.info.get("aux"))
    exif_bytes = heif_file.info.get("exif")

    try:
        pil_image = heif_file.to_pillow()
        pil_image = ImageOps.exif_transpose(pil_image)
        array = np.asarray(pil_image)
    except ValueError:
        # Pillowが表現できないモード（16ビットRGB等）。ビット深度を保ったまま
        # pillow-heifのバッファから直接numpy配列を取得し、EXIF方向補正も手動で行う。
        array = np.asarray(heif_file)
        array = apply_exif_orientation(array, exif_bytes)

    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    elif array.shape[-1] == 4:
        array = array[:, :, :3]

    pixels = normalize_to_float01(array, bit_depth)

    return LoadedImage(
        pixels=pixels,
        bit_depth=bit_depth,
        color_space="sRGB",
        icc_profile=icc_profile,
        has_hdr_gain_map=has_hdr_gain_map,
        source_path=path,
        file_size_bytes=stat.st_size,
        file_mtime=stat.st_mtime,
    )
