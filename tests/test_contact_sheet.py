"""コンタクトシート(設計書8.3、11.1)"""

import io
from pathlib import Path
from threading import Event

import film
import numpy as np
import pytest
from PIL import Image, ImageCms

from filmscan135.app.batch import ContactSheet, ExportJob, ExportResult, ExportStatus
from filmscan135.core.models import RollSettings, ToneSettings
from filmscan135.imaging import contact_sheet
from filmscan135.imaging.contact_sheet import COLUMNS, LONG_SIDE, draw, thumbnail

NAMES = [f"IMG_{i}.HEIC" for i in range(1, 9)]


def patch(level, w=LONG_SIDE, h=320):
    return np.full((h, w), level, np.uint8)


def levels(sheet, wanted):
    """その明るさのコマの (左, 上, 右, 下)。文字の縁の灰色は数えない"""
    same = np.abs(sheet.astype(int) - wanted) <= 1
    x, y = (np.flatnonzero(same.sum(axis) > 200) for axis in (0, 1))
    return x[0], y[0], x[-1] + 1, y[-1] + 1


@pytest.mark.parametrize("shape, wanted", [((1000, 1500), (320, 480)), ((1500, 1000), (480, 320)), ((100, 150), (320, 480)),
                                           ((3000, 2), (480, 1))])
def test_thumbnail(shape, wanted):
    x = thumbnail(np.rot90(np.full(shape[::-1], 0.6, np.float32), -1))  # 回した画像は、メモリの並びが逆になっている
    assert x.shape == wanted and x.dtype == np.uint8 and (x == 153).all()


def test_order_and_size():
    """左上から右へ、6つずつ並ぶ。縦位置のコマも、横位置のコマと同じ長辺で載る"""
    frames = [(f"IMG_{i}", patch(100 + 10 * i, *((320, LONG_SIDE) if i == 2 else ()))) for i in range(8)]
    sheet = draw("フィルム 1", frames)
    at = [levels(sheet, 100 + 10 * i) for i in range(8)]
    assert [(r - l, b - t) for l, t, r, b in at] == [(320, 480) if i == 2 else (480, 320) for i in range(8)]
    lefts, bottoms = [a[0] for a in at], [a[3] for a in at]
    assert lefts[:COLUMNS] == sorted(lefts[:COLUMNS]) and lefts[6:] == lefts[:2]
    assert len(set(bottoms[:6])) == 1 and bottoms[6] == bottoms[7] > bottoms[0] + 320  # 名前の入るすき間がある
    assert (sheet[bottoms[0]:at[6][1]] < 128).any()  # 名前
    assert (sheet[:at[2][1]] < 60).any()  # 見出し
    assert (sheet[-20:] == 255).all() and (sheet[:, -20:] == 255).all()


def test_few_frames():
    sheet = draw("", [("a", patch(90)), ("b", patch(120))])
    assert sheet.shape[1] < 2.5 * LONG_SIDE and levels(sheet, 90)[2] < levels(sheet, 120)[0]


def test_long_names_do_not_overlap():
    long = "とても長い名前" * 10
    sheet = draw(long, [(long + "1", patch(90)), (long + "2", patch(90))])
    l, t, r, b = levels(sheet, 90)
    middle = (l + r) // 2
    assert (sheet[b:, middle - 8:middle + 8] == 255).all() and (sheet[:, :40] == 255).all() and (sheet[:, -40:] == 255).all()
    font = contact_sheet._font(24)
    assert contact_sheet._fit("PXL_20261227_101112345", font, 150).startswith("…")
    assert contact_sheet._fit("PXL_20261227_101112345", font, 150).endswith("345")  # 見分けの付く、終わりの方を残す
    assert contact_sheet._fit("IMG_0001", font, 150) == "IMG_0001"


def test_without_japanese_fonts(monkeypatch):
    contact_sheet._font.cache_clear()
    monkeypatch.setattr(contact_sheet, "_FONTS", ("ない.ttc",))
    try:
        assert draw("名前", [("IMG_1", patch(90))]).size
    finally:
        contact_sheet._font.cache_clear()


# ---------------------------------------------------------------- 書き出しの結果から作る


def job(out, name):
    return ExportJob(film.solo(name, 1.0), None, None, ToneSettings(), 0, out / f"{Path(name).stem}_positive.jpg")


def result(name, status=ExportStatus.SAVED):
    small = patch(100 + 10 * NAMES.index(name)) if status in (ExportStatus.SAVED, ExportStatus.SKIPPED) else None
    return ExportResult(name, status, small=small)


def shown(path):
    """載っているコマ"""
    with Image.open(path) as im:
        x = np.asarray(im).astype(int)
    return [n for i, n in enumerate(NAMES) if (np.abs(x - 100 - 10 * i) <= 1).sum() > LONG_SIDE * 300]


@pytest.fixture
def make(tmp_path):
    def f(names=NAMES[:3], **k):
        folder = tmp_path / "ロール 1"
        folder.mkdir(exist_ok=True)
        r = RollSettings(contact_sheet=True, **k)
        return ContactSheet(folder, [job(folder / "positive", n) for n in names], r)
    return f


def test_saved_after_the_last_frame(make, tmp_path):
    sheet, seen = make(), []
    for x in sheet.collect(result(n) for n in reversed(NAMES[:3])):  # 結果は、終わった順に届く
        seen.append((x.frame_id, sheet.path))
    assert seen == [(n, None) for n in reversed(NAMES[:3])]
    assert sheet.path == tmp_path / "ロール 1" / "positive" / "ロール 1_コンタクトシート.jpg" and sheet.error is None
    assert shown(sheet.path) == NAMES[:3]
    assert [p.name for p in sheet.path.parent.iterdir()] == [sheet.path.name]
    with Image.open(sheet.path) as im:
        x = np.asarray(im)
        assert im.mode == "L" and ImageCms.ImageCmsProfile(io.BytesIO(im.info["icc_profile"])) and not im.getexif()
    lefts = [levels(x, 100 + 10 * i)[0] for i in range(3)]
    assert lefts == sorted(lefts)  # 並びは、写真の順


@pytest.mark.parametrize("conflict, name", [("suffix", "ロール 1_コンタクトシート_2.jpg"), ("skip", "ロール 1_コンタクトシート_2.jpg"),
                                            ("overwrite", "ロール 1_コンタクトシート.jpg")])
def test_sheet_with_the_same_name(make, conflict, name):
    """「書き出さない」でも作る。前のシートには、後から確定したコマが載っていないため"""
    first = make(NAMES[:2])
    list(first.collect(map(result, NAMES[:2])))
    sheet = make(on_conflict=conflict)
    list(sheet.collect([result(NAMES[0], ExportStatus.SKIPPED), result(NAMES[1], ExportStatus.SKIPPED), result(NAMES[2])]))
    assert sheet.path.name == name and shown(sheet.path) == NAMES[:3]
    assert conflict == "overwrite" or shown(first.path) == NAMES[:2]


def test_retry_makes_it_again_in_the_same_file(make):
    sheet = make()
    list(sheet.collect([result(NAMES[0]), result(NAMES[1], ExportStatus.FAILED), result(NAMES[2])]))
    first = sheet.path
    assert shown(first) == [NAMES[0], NAMES[2]]
    list(sheet.collect([result(NAMES[1])]))
    assert sheet.path == first and shown(first) == NAMES[:3] and len(list(first.parent.iterdir())) == 1


def test_nothing_to_make(make):
    sheet, cancel = make(), Event()
    for x in sheet.collect(map(result, NAMES[:3]), cancel):
        cancel.set()
    assert sheet.path is None and sheet.error is None
    sheet = make()
    list(sheet.collect(result(n, ExportStatus.FAILED) for n in NAMES[:3]))
    assert sheet.path is None and sheet.error is None and not (Path(sheet._dst).parent).exists()


def test_failure_keeps_the_results(make, monkeypatch):
    sheet = make(on_conflict="overwrite")
    sheet._dst.mkdir(parents=True)  # 同じ名前のフォルダがあり、書けない
    assert len(list(sheet.collect(map(result, NAMES[:3])))) == 3
    assert sheet.path is None and sheet.error == "書き出し先に保存できませんでした"
    sheet._dst.rmdir()
    list(sheet.collect([]))  # 書き出すコマが残っていなくても、作り直せる
    assert sheet.error is None and shown(sheet.path) == NAMES[:3]


def test_folder_without_a_name():
    root = Path(Path.cwd().anchor)
    assert ContactSheet(root, [], RollSettings())._dst == root / "positive" / "コンタクトシート.jpg"
