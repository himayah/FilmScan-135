"""実写のフォルダを画面で開き、自動では枠がずれる0516を、ドラッグだけで直す(GUI設計書7章)"""

import shutil

import gui_kit
import pytest
import samples
from gui_kit import at, drag, key, settle, wait
from PySide6.QtCore import QPoint, Qt

from filmscan135.app.roll_session import Category
from filmscan135.gui import pictures
from filmscan135.imaging.lattice import px_to_film

pytestmark = [*samples.marks("samples_gui"), pytest.mark.usefixtures("local_data")]
NAME = "IMG_0516.HEIC"


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    with samples.pool() as ex:
        yield samples.Samples(tmp_path_factory, ex)


def test_drag_0516(data, tmp_path, monkeypatch):
    monkeypatch.setattr(pictures, "worker_count", lambda *_: 1)
    names = data.rolls_of[data.frames["IMG_0516"].path.parent.name]
    folder = tmp_path / "fs003"
    folder.mkdir()
    for n in names:
        shutil.copy(data.frames[n].path, folder)
    w = gui_kit.open_window(gui_kit.FakeWorkers({f"{n}.HEIC": samples.load(data.work, n) for n in names}), folder)
    try:
        s, view = w.controller.session, w.frame.strip
        w.open_frame(NAME)
        settle(w)
        right = float(px_to_film(s.analysis(NAME).map, samples.manual_centers()["IMG_0516"])[0, 0])
        truth = data.manual_box("IMG_0516")
        assert abs(s.box(NAME).left.mid - truth.left.mid) > 5 and s.category(NAME) is Category.REVIEW
        start = at(w, s.position(NAME), 14)
        drag(view.viewport(), start, start + QPoint(at(w, right, 14).x() - start.x(), 0))
        settle(w)
        box = s.box(NAME)
        assert abs(box.left.mid - truth.left.mid) < 0.3 and abs(box.right.mid - truth.right.mid) < 0.3
        assert s.category(NAME) is Category.REVIEW  # 確定するまでは、要確認のまま
        before = s.counts()[Category.REVIEW]
        key(w.frame.frames.list, Qt.Key.Key_Return)
        assert s.category(NAME) is Category.APPROVED and s.counts()[Category.REVIEW] == before - 1
        w.controller.open(NAME)
        wait(lambda: w.controller.pictures._thumb_current(NAME))
    finally:
        w.controller.shutdown()
        w.deleteLater()
        gui_kit.pause(0)
