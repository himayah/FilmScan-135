from pathlib import Path

from filmscan.app_logic.settings_repository import SettingsRepository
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
    Point,
    ProcessingSettings,
    QuadCorners,
    SourceImageRef,
)


def _make_settings(image_path: Path) -> ProcessingSettings:
    ref = SourceImageRef.from_path(image_path)
    quad = QuadCorners(Point(1, 2), Point(3, 4), Point(5, 6), Point(7, 8))
    return ProcessingSettings(
        schema_version=CURRENT_SCHEMA_VERSION,
        source_image=ref,
        frame_type=FrameType.NORMAL,
        film_area_corners=quad,
        image_area_corners=None,
        crop_target=CropTarget.FILM_AREA,
        color_type=ColorType.COLOR,
        negapos_type=NegaPosiType.NEGATIVE,
        rotation_angle=1.5,
        mirror_mode=MirrorMode.HORIZONTAL,
        invert_mode=InvertMode.FILM_BASE,
        color_correction=ColorCorrectionParams(film_base_rgb=(0.9, 0.55, 0.3)),
        output_size_long_edge=4000,
        output_format=OutputFormat.JPEG,
        output_quality=90,
    )


def test_settings_path_follows_naming_convention(tmp_path):
    image_path = tmp_path / "IMG_0001.jpg"
    repo = SettingsRepository()
    expected = tmp_path / "processed" / "IMG_0001_processed.json"
    assert repo.settings_path_for(image_path) == expected


def test_save_and_load_roundtrip(tmp_path):
    image_path = tmp_path / "sample.jpg"
    image_path.write_bytes(b"0" * 100)

    settings = _make_settings(image_path)
    repo = SettingsRepository()
    repo.save(settings)

    loaded = repo.load(image_path)
    assert loaded == settings


def test_load_returns_none_when_file_modified(tmp_path):
    image_path = tmp_path / "sample.jpg"
    image_path.write_bytes(b"0" * 100)

    settings = _make_settings(image_path)
    repo = SettingsRepository()
    repo.save(settings)

    image_path.write_bytes(b"0" * 200)  # サイズを変更 = 別画像とみなされるべき
    assert repo.load(image_path) is None


def test_load_returns_none_when_no_settings_file(tmp_path):
    image_path = tmp_path / "sample.jpg"
    image_path.write_bytes(b"0" * 100)
    repo = SettingsRepository()
    assert repo.load(image_path) is None
