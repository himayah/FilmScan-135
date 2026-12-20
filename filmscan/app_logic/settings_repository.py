"""処理設定の読み書き（詳細設計書 6.1節）。"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Optional

from filmscan.core.models import (
    CURRENT_SCHEMA_VERSION,
    ColorCorrectionParams,
    ColorType,
    CropTarget,
    FrameType,
    InvertMode,
    MirrorMode,
    NegaPosiType,
    OutputFormat,
    ProcessingSettings,
    QuadCorners,
    SourceImageRef,
)


class SettingsRepository:
    def settings_path_for(self, image_path: Path) -> Path:
        return image_path.parent / "processed" / f"{image_path.stem}_processed.json"

    def load(self, image_path: Path) -> Optional[ProcessingSettings]:
        settings_path = self.settings_path_for(image_path)
        if not settings_path.exists():
            return None

        try:
            raw = json.loads(settings_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        raw = self.migrate(raw)

        source_ref = SourceImageRef(
            path=raw["source_image"]["path"],
            size_bytes=raw["source_image"]["size_bytes"],
            mtime=raw["source_image"]["mtime"],
        )
        if not source_ref.matches(image_path):
            return None

        return _settings_from_dict(raw)

    def save(self, settings: ProcessingSettings) -> Path:
        """saver.pyの画像保存と同様、一時ファイル+os.replace()による原子的な書き込みを行う。
        書き込み中断時にJSONファイルが破損したまま残ることを防ぐ。"""
        image_path = Path(settings.source_image.path)
        settings_path = self.settings_path_for(image_path)
        settings_path.parent.mkdir(parents=True, exist_ok=True)

        data = _settings_to_dict(settings)
        tmp_path = settings_path.with_name(f"{settings_path.stem}.{uuid.uuid4().hex}.tmp")
        try:
            tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_path, settings_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return settings_path

    def migrate(self, raw: dict) -> dict:
        """raw["schema_version"]がCURRENT_SCHEMA_VERSIONより小さい場合、
        バージョンごとの変換関数を順に適用する。version 1のみの現時点では変換は発生しない。"""
        version = raw.get("schema_version", CURRENT_SCHEMA_VERSION)
        if version != CURRENT_SCHEMA_VERSION:
            raw = dict(raw)
            raw["schema_version"] = CURRENT_SCHEMA_VERSION
        return raw


def _quad_to_dict(quad: Optional[QuadCorners]) -> Optional[dict]:
    if quad is None:
        return None
    return {
        "top_left": list(quad.top_left.to_tuple()),
        "top_right": list(quad.top_right.to_tuple()),
        "bottom_right": list(quad.bottom_right.to_tuple()),
        "bottom_left": list(quad.bottom_left.to_tuple()),
    }


def _quad_from_dict(data: Optional[dict]) -> Optional[QuadCorners]:
    if data is None:
        return None
    return QuadCorners.from_points(
        [
            tuple(data["top_left"]),
            tuple(data["top_right"]),
            tuple(data["bottom_right"]),
            tuple(data["bottom_left"]),
        ]
    )


def _settings_to_dict(settings: ProcessingSettings) -> dict:
    cc = settings.color_correction
    return {
        "schema_version": settings.schema_version,
        "source_image": {
            "path": settings.source_image.path,
            "size_bytes": settings.source_image.size_bytes,
            "mtime": settings.source_image.mtime,
        },
        "frame_type": settings.frame_type.value,
        "film_area_corners": _quad_to_dict(settings.film_area_corners),
        "image_area_corners": _quad_to_dict(settings.image_area_corners),
        "crop_target": settings.crop_target.value,
        "color_type": settings.color_type.value,
        "negapos_type": settings.negapos_type.value,
        "rotation_angle": settings.rotation_angle,
        "mirror_mode": settings.mirror_mode.value,
        "invert_mode": settings.invert_mode.value,
        "color_correction": {
            "film_base_rgb": list(cc.film_base_rgb) if cc.film_base_rgb else None,
            "orange_mask_gain": list(cc.orange_mask_gain) if cc.orange_mask_gain else None,
            "black_point": list(cc.black_point),
            "white_point": list(cc.white_point),
            "gamma": cc.gamma,
        },
        "output_size_long_edge": settings.output_size_long_edge,
        "output_format": settings.output_format.value,
        "output_quality": settings.output_quality,
    }


def _settings_from_dict(raw: dict) -> ProcessingSettings:
    cc_raw = raw["color_correction"]
    color_correction = ColorCorrectionParams(
        film_base_rgb=tuple(cc_raw["film_base_rgb"]) if cc_raw.get("film_base_rgb") else None,
        orange_mask_gain=(
            tuple(cc_raw["orange_mask_gain"]) if cc_raw.get("orange_mask_gain") else None
        ),
        black_point=tuple(cc_raw["black_point"]),
        white_point=tuple(cc_raw["white_point"]),
        gamma=cc_raw["gamma"],
    )

    return ProcessingSettings(
        schema_version=raw["schema_version"],
        source_image=SourceImageRef(
            path=raw["source_image"]["path"],
            size_bytes=raw["source_image"]["size_bytes"],
            mtime=raw["source_image"]["mtime"],
        ),
        frame_type=FrameType(raw["frame_type"]),
        film_area_corners=_quad_from_dict(raw["film_area_corners"]),
        image_area_corners=_quad_from_dict(raw["image_area_corners"]),
        crop_target=CropTarget(raw["crop_target"]),
        color_type=ColorType(raw["color_type"]),
        negapos_type=NegaPosiType(raw["negapos_type"]),
        rotation_angle=raw["rotation_angle"],
        mirror_mode=MirrorMode(raw["mirror_mode"]),
        invert_mode=InvertMode(raw["invert_mode"]),
        color_correction=color_correction,
        output_size_long_edge=raw["output_size_long_edge"],
        output_format=OutputFormat(raw["output_format"]),
        output_quality=raw["output_quality"],
    )
