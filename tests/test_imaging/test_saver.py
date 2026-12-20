import numpy as np
import pytest

from filmscan.core.models import OutputFormat
from filmscan.imaging.saver import resolve_output_path, save_output_image


@pytest.fixture
def pixels():
    return np.random.rand(20, 30, 3).astype(np.float32)


def test_resolve_output_path_appends_suffix_on_collision(tmp_path):
    base = tmp_path / "a.jpg"
    base.write_bytes(b"existing")
    resolved = resolve_output_path(base)
    assert resolved == tmp_path / "a_001.jpg"


def test_resolve_output_path_no_collision(tmp_path):
    base = tmp_path / "a.jpg"
    assert resolve_output_path(base) == base


def test_save_creates_numbered_file_on_repeat_save(tmp_path, pixels):
    target = tmp_path / "out.jpg"
    first = save_output_image(pixels, target, OutputFormat.JPEG, 90, 8, None)
    second = save_output_image(pixels, target, OutputFormat.JPEG, 90, 8, None)
    assert first == target
    assert second == tmp_path / "out_001.jpg"
    assert first.exists() and second.exists()


def test_16bit_tiff_roundtrip(tmp_path, pixels):
    import cv2

    target = tmp_path / "out.tiff"
    saved = save_output_image(pixels, target, OutputFormat.TIFF, None, 16, None)
    reread = cv2.imread(str(saved), cv2.IMREAD_UNCHANGED)
    assert reread.dtype == np.uint16


def test_save_failure_does_not_touch_existing_file(tmp_path, pixels, monkeypatch):
    target = tmp_path / "out.jpg"
    save_output_image(pixels, target, OutputFormat.JPEG, 90, 8, None)
    original_bytes = target.read_bytes()

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("filmscan.imaging.saver._write_8bit", boom)

    with pytest.raises(Exception):
        save_output_image(pixels, target, OutputFormat.JPEG, 90, 8, None)

    # 失敗時は既存ファイル(out.jpg)が破壊されていないこと。保存は同名衝突のため
    # out_001.jpgへの書き込みを試みて失敗するはずで、その一時ファイルも残らないこと。
    assert target.read_bytes() == original_bytes
    assert not (tmp_path / "out_001.jpg").exists()
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob("*.jpg.*")) == []
