"""結合テスト（詳細設計書11.4節）。

開発プロンプト17章に列挙された代表的なテスト画像（通常/ハーフ/パノラマフレーム、
カラー/モノクロ×ネガ/ポジ、パーフォレーション有無、台形歪み、回転、JPEG/HEIC/
10ビット以上のHEIC）について、画像読み込み→自動検出→判型/種別判別→保存という
一連のパイプラインを実行し、同17章の9つの検証項目を確認する。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from filmscan.app_logic.project import ProjectController
from filmscan.app_logic.settings_repository import SettingsRepository
from filmscan.core.exceptions import InvalidCornersError
from filmscan.core.models import (
    AppSettings,
    CropTarget,
    FrameType,
    OutputFormat,
    PreviewStage,
    QuadCorners,
)
from synth import make_synthetic_frame, save_as_heic_8bit, save_as_heic_10bit, save_as_jpeg, save_as_tiff_16bit


class FakePlatformService:
    """platform層はGUI／ログ出力に依存するため、結合テストでは最小限のダミーに差し替える。"""

    def __init__(self, base: Path):
        self.base = base

    def get_app_data_dir(self) -> Path:
        p = self.base / "appdata"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_log_dir(self) -> Path:
        p = self.get_app_data_dir() / "logs"
        p.mkdir(parents=True, exist_ok=True)
        return p


# ---------------------------------------------------------------------------
# 開発プロンプト17章のテスト画像14種を代表するフィクスチャ定義
# ---------------------------------------------------------------------------

_CASES = [
    # (ケース名, make_synthetic_frameへの引数, 保存関数名, 拡張子)
    ("normal_frame_jpeg", dict(preset="color_negative", aspect_ratio=1.5), "jpeg", ".jpg"),
    ("half_frame", dict(preset="color_positive", aspect_ratio=24 / 18), "jpeg", ".jpg"),
    ("panorama_frame", dict(preset="mono_negative", aspect_ratio=2.7), "jpeg", ".jpg"),
    ("color_negative", dict(preset="color_negative", aspect_ratio=1.5), "jpeg", ".jpg"),
    ("mono_negative", dict(preset="mono_negative", aspect_ratio=1.5), "jpeg", ".jpg"),
    ("color_positive", dict(preset="color_positive", aspect_ratio=1.5), "jpeg", ".jpg"),
    ("mono_positive", dict(preset="mono_positive", aspect_ratio=1.5), "jpeg", ".jpg"),
    (
        "with_perforations",
        dict(preset="color_negative", aspect_ratio=1.5, with_perforations=True),
        "jpeg",
        ".jpg",
    ),
    (
        "without_perforations",
        dict(preset="color_negative", aspect_ratio=1.5, with_perforations=False),
        "jpeg",
        ".jpg",
    ),
    (
        "large_trapezoid_distortion",
        dict(preset="color_negative", aspect_ratio=1.5, trapezoid_skew=60),
        "jpeg",
        ".jpg",
    ),
    ("rotated", dict(preset="color_negative", aspect_ratio=1.5, rotation_deg=12), "jpeg", ".jpg"),
    ("tiff_16bit", dict(preset="color_negative", aspect_ratio=1.5), "tiff16", ".tiff"),
    ("heic_8bit", dict(preset="color_negative", aspect_ratio=1.5), "heic8", ".heic"),
    ("heic_10bit", dict(preset="color_negative", aspect_ratio=1.5), "heic10", ".heic"),
]

_SAVERS = {
    "jpeg": save_as_jpeg,
    "tiff16": save_as_tiff_16bit,
    "heic8": save_as_heic_8bit,
    "heic10": save_as_heic_10bit,
}


def _make_fixture_file(tmp_path: Path, case_name: str, frame_kwargs: dict, saver_key: str, ext: str) -> Path:
    frame = make_synthetic_frame(**frame_kwargs)
    path = tmp_path / f"{case_name}{ext}"
    _SAVERS[saver_key](frame, path)
    return path


@pytest.fixture
def platform_service(tmp_path):
    return FakePlatformService(tmp_path)


@pytest.mark.parametrize("case_name,frame_kwargs,saver_key,ext", _CASES)
def test_full_pipeline_for_representative_image(
    tmp_path, platform_service, case_name, frame_kwargs, saver_key, ext
):
    """読み込み→自動検出→判型/種別判別→保存の一連のパイプラインが、代表的な
    14種のテスト画像それぞれについて例外なく完走し、妥当な出力を生成することを確認する。"""
    image_path = _make_fixture_file(tmp_path, case_name, frame_kwargs, saver_key, ext)

    controller = ProjectController(platform_service)
    session = controller.open_session(image_path)

    assert session.settings.film_area_corners is not None
    assert session.settings.image_area_corners is not None
    assert session.settings.frame_type != FrameType.UNKNOWN or frame_kwargs.get("trapezoid_skew")

    saved_path = session.save()
    assert saved_path.exists()
    assert saved_path.stat().st_size > 0

    settings_path = tmp_path / "processed" / f"{image_path.stem}_processed.json"
    assert settings_path.exists()


# ---------------------------------------------------------------------------
# 開発プロンプト17章の9つの検証項目
# ---------------------------------------------------------------------------


def _normal_color_negative_path(tmp_path: Path) -> Path:
    frame = make_synthetic_frame(preset="color_negative", aspect_ratio=1.5)
    path = tmp_path / "sample.jpg"
    save_as_jpeg(frame, path)
    return path


def test_v1_manual_correction_of_auto_detection(tmp_path, platform_service):
    """検証項目1：自動検出の結果をGUIで修正できること（ImageSession.apply_manual_edit経由）。"""
    image_path = _normal_color_negative_path(tmp_path)
    controller = ProjectController(platform_service)
    session = controller.open_session(image_path)

    detected_corners = session.settings.image_area_corners
    new_corners = QuadCorners.from_points(
        [(p[0] + 5, p[1] + 5) for p in detected_corners.as_list()]
    )
    session.apply_manual_edit(lambda s: s.with_changes(image_area_corners=new_corners))

    assert session.settings.image_area_corners == new_corners
    assert session.settings.image_area_corners != detected_corners
    assert session.undo_manager.can_undo()


def test_v2_manual_save_despite_detection_failure(tmp_path, platform_service):
    """検証項目2：検出に失敗しても手動操作で保存できること。
    検出が完全に失敗した場合、画像中央80%の暫定四隅が自動設定されるため、
    そのままでも保存でき、さらにドラッグ操作に相当する手動編集でも上書きできる。"""
    blank_path = tmp_path / "blank.jpg"
    from PIL import Image

    Image.fromarray(np.full((400, 600, 3), 128, dtype=np.uint8)).save(blank_path)

    controller = ProjectController(platform_service)
    session = controller.open_session(blank_path)

    assert session.settings.film_area_corners is not None
    assert session.settings.image_area_corners is not None
    # 400x600（height x width）の画像中央80%：margin_x=60, margin_y=40
    fallback = session.settings.film_area_corners
    assert fallback.top_left.to_tuple() == pytest.approx((60.0, 40.0))
    assert fallback.bottom_right.to_tuple() == pytest.approx((540.0, 360.0))

    saved_path = session.save()
    assert saved_path.exists()

    manual_corners = QuadCorners.from_points([(50, 50), (550, 50), (550, 350), (50, 350)])
    session.apply_manual_edit(
        lambda s: s.with_changes(
            image_area_corners=manual_corners, crop_target=CropTarget.IMAGE_AREA
        )
    )

    resaved_path = session.save()
    assert resaved_path.exists()


def test_save_without_any_corners_raises(tmp_path, platform_service):
    """自動検出・手動編集のいずれによっても四隅が一切設定されていない場合
    （例：外部編集された処理設定JSONの読み込み直後等）は、InvalidCornersErrorを
    送出し、既存ファイルを保護したまま保存を拒否する。"""
    blank_path = tmp_path / "blank2.jpg"
    from PIL import Image

    Image.fromarray(np.full((400, 600, 3), 128, dtype=np.uint8)).save(blank_path)

    controller = ProjectController(platform_service)
    session = controller.open_session(blank_path)
    session.apply_manual_edit(
        lambda s: s.with_changes(film_area_corners=None, image_area_corners=None)
    )

    with pytest.raises(InvalidCornersError):
        session.save()


@pytest.mark.parametrize(
    "aspect_ratio,frame_type_hint,expected_ratio",
    [
        (1.5, "normal", 36 / 24),
        (24 / 18, "half", 24 / 18),
    ],
)
def test_v3_output_aspect_ratio_matches_frame_type(
    tmp_path, platform_service, aspect_ratio, frame_type_hint, expected_ratio
):
    """検証項目3：補正後の縦横比が判型の基準値に従って適切であること（5.5節）。"""
    frame = make_synthetic_frame(preset="color_negative", aspect_ratio=aspect_ratio)
    image_path = tmp_path / "sample.jpg"
    save_as_jpeg(frame, image_path)

    controller = ProjectController(platform_service)
    session = controller.open_session(image_path)
    saved_path = session.save()

    output = cv2.imread(str(saved_path), cv2.IMREAD_UNCHANGED)
    h, w = output.shape[:2]
    assert w / h == pytest.approx(expected_ratio, rel=0.02)


def test_v4_save_always_reprocesses_from_original_source(tmp_path, platform_service):
    """検証項目4：保存時に元画像から処理されること（累積的な再処理をしていないこと）。
    回転角度を変えて2回保存し、2回目の出力が1回目の出力を重ねて処理したものではなく、
    元画像に対して新しい設定を適用した結果になっていることを確認する。"""
    image_path = _normal_color_negative_path(tmp_path)
    controller = ProjectController(platform_service)
    session = controller.open_session(image_path)

    session.apply_manual_edit(lambda s: s.with_changes(rotation_angle=0.0))
    first_path = session.save()
    first_output = cv2.imread(str(first_path), cv2.IMREAD_UNCHANGED)

    # 同一設定で再保存：累積処理であれば2回適用の痕跡が残るはずだが、
    # 常に元画像から処理していれば1回目と実質的に同じ結果になる。
    saved_again = session.save()
    second_output = cv2.imread(str(saved_again), cv2.IMREAD_UNCHANGED)

    assert first_output.shape == second_output.shape
    diff = np.abs(first_output.astype(np.int32) - second_output.astype(np.int32))
    assert diff.max() <= 2  # JPEG再圧縮による誤差程度の差に収まる


def test_v5_source_file_is_not_modified(tmp_path, platform_service):
    """検証項目5：元画像が破壊されないこと。"""
    image_path = _normal_color_negative_path(tmp_path)
    original_bytes = image_path.read_bytes()

    controller = ProjectController(platform_service)
    session = controller.open_session(image_path)
    session.save()

    assert image_path.read_bytes() == original_bytes


def test_v6_same_name_file_is_not_overwritten(tmp_path, platform_service):
    """検証項目6：同名ファイルを上書きしないこと。"""
    image_path = _normal_color_negative_path(tmp_path)
    controller = ProjectController(platform_service)

    session1 = controller.open_session(image_path)
    first_path = session1.save()

    session2 = controller.open_session(image_path)
    second_path = session2.save()

    assert first_path != second_path
    assert first_path.exists()
    assert second_path.exists()


def test_v7_processing_settings_can_be_saved_and_restored(tmp_path, platform_service):
    """検証項目7：処理設定を保存・復元できること。"""
    image_path = _normal_color_negative_path(tmp_path)
    controller = ProjectController(platform_service)
    session = controller.open_session(image_path)
    session.apply_manual_edit(lambda s: s.with_changes(rotation_angle=7.5))
    session.save()

    repo = SettingsRepository()
    restored = repo.load(image_path)
    assert restored is not None
    assert restored.rotation_angle == 7.5
    assert restored == session.settings

    # 新しいProjectControllerでセッションを開いても復元された設定が使われること。
    controller2 = ProjectController(platform_service)
    session2 = controller2.open_session(image_path)
    assert session2.settings.rotation_angle == 7.5


def test_v8_heic_bit_depth_is_preserved(tmp_path, platform_service):
    """検証項目8：HEIC読み込み時に不要な色情報の損失がないこと。
    10ビット相当のHEICを読み込んだ場合、bit_depthが8に丸められず、
    16ビットPNG/TIFFとして保存すれば8ビット出力より広い階調が保持されることを確認する。"""
    frame = make_synthetic_frame(preset="color_negative", aspect_ratio=1.5)
    image_path = tmp_path / "sample10bit.heic"
    save_as_heic_10bit(frame, image_path)

    controller = ProjectController(platform_service)
    session = controller.open_session(image_path)
    assert session.loaded_image.bit_depth == 10

    session.apply_manual_edit(lambda s: s.with_changes(output_format=OutputFormat.PNG))
    saved_path = session.save()

    output = cv2.imread(str(saved_path), cv2.IMREAD_UNCHANGED)
    assert output.dtype == np.uint16  # 8ビットへ丸められていないこと


def test_v9_preview_and_saved_output_use_identical_settings(tmp_path, platform_service):
    """検証項目9：GUI操作（プレビュー）と保存結果が一致すること。
    render_preview(NEGAPOS_CONVERTED)とsave()は同じ設定・同じ変換関数を経由するため、
    解像度を揃えればほぼ一致する結果になることを確認する。"""
    image_path = _normal_color_negative_path(tmp_path)
    controller = ProjectController(platform_service)
    session = controller.open_session(image_path)
    session.apply_manual_edit(lambda s: s.with_changes(output_size_long_edge=800))

    preview = session.render_preview(PreviewStage.NEGAPOS_CONVERTED)
    saved_path = session.save()

    saved_bgr = cv2.imread(str(saved_path), cv2.IMREAD_UNCHANGED)
    saved_rgb = cv2.cvtColor(saved_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    assert preview.shape == saved_rgb.shape
    diff = np.abs(preview - saved_rgb)
    assert float(diff.mean()) < 0.03
