"""ファイル保存モジュール（詳細設計書 5.8節）。

実装時の確認事項（詳細設計書作成時点では未検証だった点）:
Pillowは16ビット単一チャンネル（モード "I;16"）の保存はできるが、16ビット3チャンネル
（RGB）画像は標準APIでは扱えないことが判明した（3チャンネルの場合は内部的に8ビットへ
丸められる）。そのため、8ビット出力（JPEG、および8ビットのPNG/TIFF）はICCプロファイルを
埋め込める Pillow で書き出し、16ビット出力（元画像が8ビット超のPNG/TIFF）はOpenCVの
``cv2.imwrite`` で書き出す方式とする。``cv2.imwrite`` はICCプロファイルの埋め込みに
対応しないため、16ビット出力時はICCプロファイルを埋め込まない（既知の制限事項）。
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from filmscan.core.exceptions import SaveError
from filmscan.core.models import OutputFormat


def resolve_output_path(base_path: Path) -> Path:
    """base_pathが既に存在する場合、_001, _002 ... の連番を付加して重複しないパスを返す。"""
    if not base_path.exists():
        return base_path

    stem = base_path.stem
    suffix = base_path.suffix
    parent = base_path.parent

    counter = 1
    while True:
        candidate = parent / f"{stem}_{counter:03d}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def save_output_image(
    pixels: np.ndarray,
    output_path: Path,
    output_format: OutputFormat,
    quality: Optional[int],
    source_bit_depth: int,
    icc_profile: Optional[bytes],
) -> Path:
    final_path = resolve_output_path(output_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)

    use_16bit = output_format != OutputFormat.JPEG and source_bit_depth > 8
    # 拡張子を末尾に保つ（cv2.imwriteは拡張子から書き込み形式を判定するため）。
    tmp_path = final_path.with_name(f"{final_path.stem}.{uuid.uuid4().hex}{final_path.suffix}")

    try:
        if use_16bit:
            _write_16bit(pixels, tmp_path, output_format)
        else:
            _write_8bit(pixels, tmp_path, output_format, quality, icc_profile)
        os.replace(tmp_path, final_path)
    except Exception as exc:  # noqa: BLE001
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise SaveError(f"画像の保存に失敗しました: {final_path} ({exc})") from exc

    return final_path


def _write_8bit(
    pixels: np.ndarray,
    tmp_path: Path,
    output_format: OutputFormat,
    quality: Optional[int],
    icc_profile: Optional[bytes],
) -> None:
    # Pythonのfloatリテラルをそのまま乗じると、NumPy<2.0の型昇格規則ではfloat32配列が
    # float64へ昇格し、フル解像度画像で一時的にメモリ使用量が倍になる。np.float32を明示し、
    # インストールされるNumPyのバージョンに依存しないようにする。
    array_u8 = np.clip(pixels * np.float32(255.0) + np.float32(0.5), 0, 255).astype(np.uint8)
    img = Image.fromarray(array_u8, mode="RGB")

    save_kwargs: dict = {}
    if icc_profile:
        save_kwargs["icc_profile"] = icc_profile

    if output_format == OutputFormat.JPEG:
        img.save(tmp_path, format="JPEG", quality=quality or 90, **save_kwargs)
    elif output_format == OutputFormat.PNG:
        img.save(tmp_path, format="PNG", **save_kwargs)
    elif output_format == OutputFormat.TIFF:
        img.save(tmp_path, format="TIFF", **save_kwargs)
    else:
        raise ValueError(f"未対応の出力形式です: {output_format}")


def _write_16bit(pixels: np.ndarray, tmp_path: Path, output_format: OutputFormat) -> None:
    array_u16 = np.clip(pixels * np.float32(65535.0) + np.float32(0.5), 0, 65535).astype(np.uint16)
    bgr = cv2.cvtColor(array_u16, cv2.COLOR_RGB2BGR)

    ok = cv2.imwrite(str(tmp_path), bgr)
    if not ok:
        raise SaveError(f"16ビット画像の書き込みに失敗しました: {tmp_path}")
