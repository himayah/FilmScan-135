"""設定の保存(設計書8.1)"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from filmscan135.app import sidecar
from filmscan135.app.sidecar import Item, Sidecar, Source
from filmscan135.core.exceptions import SettingsSaveError
from filmscan135.core.models import FrameSettings, RollSettings, ToneSettings

QUAD = [(1.5, 2.0), (300.0, 2.0), (300.0, 200.0), (1.0, 200.0)]
SOURCE = Source(1048576, (4032, 3024))
ITEMS = {
    "IMG_0516.HEIC": Item(FrameSettings(center_px=(1741.9, 1464.5), approved=True, approved_edges_px=QUAD), SOURCE),
    "回転 0.jpg": Item(FrameSettings(quarter_turns=0), SOURCE),
    "いろいろ.png": Item(FrameSettings(edge_offset_mm={"L": -0.25, "T": 3.0}, quad_px=QUAD, quarter_turns=3, exclude=True,
                                  tone=ToneSettings(1.2, -0.2, 0.6))),
}
ROLL = RollSettings(True, True, Path("D:/出力"), "tiff", 80, 8, "skip", True)


@pytest.fixture
def folder(tmp_path, local_data):
    p = tmp_path / "ロール 1"
    p.mkdir()
    return p


def write(path, **changes):
    data = {"schema_version": 2, "app": "filmscan135", "saved_at": "2026-12-24T10:15:00+09:00", "roll_settings": {}, "frames": {}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data | changes, ensure_ascii=False), "utf8")


def test_round_trip(folder):
    s = Sidecar(folder)
    assert s.load() == sidecar.Loaded()
    assert s.save(ROLL, ITEMS) == folder / "filmscan135.json"
    got = Sidecar(folder).load()
    assert got == sidecar.Loaded(ROLL, ITEMS)
    assert [p.name for p in folder.iterdir()] == ["filmscan135.json"]


def test_defaults_are_not_written(folder):
    s = Sidecar(folder)
    s.save(RollSettings(mirror=True), {"a.png": Item(FrameSettings(quarter_turns=0), SOURCE)})
    data = json.loads((folder / "filmscan135.json").read_text("utf8"))
    assert data.pop("saved_at")[-6] in "+-"  # 時差付き
    assert data == {"schema_version": 2, "app": "filmscan135", "roll_settings": {"mirror": True},
                    "frames": {"a.png": {"source": {"bytes": 1048576, "size": [4032, 3024]}, "quarter_turns": 0}}}


def test_example_in_the_design(folder):
    """設計書8.1の例を、そのまま読む"""
    text = (Path(__file__).parents[1] / "dev/docs/アプリ設計書_opus.md").read_text("utf8")
    text = text[text.index("## 8.1"):]
    (folder / "filmscan135.json").write_text(text.split("```json")[1].split("```")[0], "utf8")
    got = Sidecar(folder).load()
    assert got.can_save and got.kept == () and got.roll == RollSettings(mirror=True, include_perforation=True)
    s = got.items["IMG_0516.HEIC"].settings
    assert s.center_px == (1741.9, 1464.5) and s.approved and len(s.approved_edges_px) == 4
    assert got.items["IMG_0472.HEIC"] == Item(FrameSettings(quarter_turns=3), SOURCE)


def test_bom_and_unknown_items_are_accepted(folder, caplog):
    write(folder / "filmscan135.json", roll_settings={"mirror": True, "未知": 1})
    p = folder / "filmscan135.json"
    p.write_bytes(b"\xef\xbb\xbf" + p.read_bytes())  # メモ帳で保存したもの
    assert Sidecar(folder).load().roll.mirror and "未知" in caplog.text


# ---------------------------------------------------------------- 読めないファイル

BROKEN = [
    b"", b"{", b"\xff\xfe\x00", b"[]", b"[" * 100000,
    dict(app="ほかのアプリ"), dict(schema_version=1), dict(schema_version="2"), dict(schema_version=True),
    dict(saved_at=None), dict(saved_at="きのう"), dict(saved_at="2026-12-24T10:15:00"),
    dict(roll_settings=[]), dict(roll_settings={"mirror": 1}), dict(roll_settings={"output_format": "png"}),
    dict(roll_settings={"output_format": []}), dict(roll_settings={"jpeg_quality": 100}), dict(roll_settings={"output_dir": 3}),
    dict(frames=[]), dict(frames={"a": None}),
    *(dict(frames={"a": x}) for x in (
        {"center_px": [1]}, {"center_px": [1, "2"]}, {"center_px": [1, float("nan")]}, {"center_px": [1, 10**400]},
        {"edge_offset_mm": {"X": 1}}, {"edge_offset_mm": {"L": 3.1}}, {"quad_px": [[1, 2]] * 3}, {"approved": "yes"},
        {"quarter_turns": 4}, {"quarter_turns": None}, {"quarter_turns": 1.0}, {"tone": {"gamma": 9}}, {"tone": 1},
        {"source": {"bytes": 1}}, {"source": {"bytes": 1, "size": [0, 1]}}, {"source": {"size": [1, 1]}})),
]


@pytest.mark.parametrize("content", BROKEN, ids=range(len(BROKEN)))
def test_broken_file_is_kept(folder, content):
    p = folder / "filmscan135.json"
    p.write_bytes(content) if isinstance(content, bytes) else write(p, **content)
    raw = p.read_bytes()
    s = Sidecar(folder)
    got = s.load()
    assert (got.roll, got.items, got.can_save, got.too_new) == (RollSettings(), {}, True, False)
    assert len(got.kept) == 1 and got.kept[0].name.startswith("filmscan135.json.broken-20")
    s.save(ROLL, ITEMS)
    assert got.kept[0].read_bytes() == raw and Sidecar(folder).load().items == ITEMS


def test_broken_twice_in_a_second(folder):
    kept = set()
    for i in range(3):
        (folder / "filmscan135.json").write_text(f"壊れた{i}", "utf8")
        kept.update(Sidecar(folder).load().kept)
    assert sorted(p.read_text("utf8") for p in kept) == ["壊れた0", "壊れた1", "壊れた2"]


def test_broken_file_that_cannot_be_renamed(folder, monkeypatch):
    (folder / "filmscan135.json").write_text("{", "utf8")
    monkeypatch.setattr(sidecar.os, "rename", lambda *_: (_ for _ in ()).throw(PermissionError()))
    got = Sidecar(folder).load()
    assert not got.can_save and got.kept == (folder / "filmscan135.json",)


def test_newer_version(folder):
    write(folder / "filmscan135.json", schema_version=5, frames="知らない形")
    raw = (folder / "filmscan135.json").read_bytes()
    got = Sidecar(folder).load()
    assert got.too_new and not got.can_save and got.items == {}
    assert (folder / "filmscan135.json").read_bytes() == raw and len(list(folder.iterdir())) == 1


def test_unreadable_file_is_not_renamed(folder):
    (folder / "filmscan135.json").mkdir()  # 開けないものの代わり
    got = Sidecar(folder).load()
    assert not got.can_save and not got.too_new and (folder / "filmscan135.json").is_dir()


# ---------------------------------------------------------------- 予備の場所


def refuse(folder, monkeypatch):
    """folder への書き込みだけを失敗させる"""
    real = os.replace

    def replace(a, b):
        if Path(b).parent == folder:
            raise PermissionError("書けない")
        real(a, b)

    monkeypatch.setattr(sidecar.os, "replace", replace)


def test_spare_wins_at_the_same_time(folder, monkeypatch):
    """速い PC では、2つの保存の日時が、1ミリ秒まで同じになることがある"""
    class Stopped(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2027, 1, 2, 12, tzinfo=timezone.utc)

    monkeypatch.setattr(sidecar, "datetime", Stopped)
    s = Sidecar(folder)
    s.save(RollSettings(), {})
    with monkeypatch.context() as m:
        refuse(folder, m)
        assert s.save(ROLL, ITEMS) == s.spare
    got = s.load()
    assert got.items == ITEMS and got.roll == ROLL and got.move


def test_spare_place(folder, local_data, monkeypatch):
    s = Sidecar(folder)
    s.save(RollSettings(), {})
    with monkeypatch.context() as m:
        refuse(folder, m)
        spare = s.save(ROLL, ITEMS)
        assert spare.parent == local_data / "sidecars" and len(spare.stem) == 16
        assert json.loads(spare.read_text("utf8"))["folder"] == str(folder)
        assert [p.name for p in folder.iterdir()] == ["filmscan135.json"]  # 書きかけは残らない
        got = Sidecar(str(folder).upper() + os.sep).load()  # 大文字と小文字、末尾の区切りによらず同じ場所
        assert got.items == ITEMS and got.roll == ROLL and got.move
    assert Sidecar(folder).save(got.roll, got.items) == folder / "filmscan135.json"  # 書けるようになったら戻す
    assert not spare.exists()
    got = Sidecar(folder).load()
    assert got.items == ITEMS and not got.move


def test_newer_of_the_two_places(folder):
    s = Sidecar(folder)
    times = ("2026-12-24T10:15:00+09:00", "2026-12-24T01:15:01+00:00")  # 後の方が1秒新しい
    for a, b, mirror in ((*times, False), (*times[::-1], True)):
        write(s.path, saved_at=a, roll_settings={"mirror": True})
        write(s.spare, saved_at=b)
        got = s.load()
        assert got.roll.mirror is mirror and got.move
    s.path.write_text("{", "utf8")  # 片方が壊れていれば、もう片方を使う
    got = s.load()
    assert got.roll == RollSettings() and len(got.kept) == 1 and got.can_save


def test_newer_version_in_the_spare_place(folder):
    s = Sidecar(folder)
    write(s.path, roll_settings={"mirror": True})
    write(s.spare, schema_version=5)
    assert s.load() == sidecar.Loaded(can_save=False, too_new=True)


def test_nowhere_to_save(folder, local_data):
    s = Sidecar(folder / "ない")
    local_data.mkdir()
    (local_data / "sidecars").write_text("フォルダを作れない", "utf-8")
    with pytest.raises(SettingsSaveError):
        s.save(ROLL, ITEMS)


def test_values_that_could_not_be_read_back_are_not_written(folder):
    s = Sidecar(folder)
    s.save(ROLL, ITEMS)
    for roll, item in ((RollSettings(jpeg_quality=100), {}), (ROLL, {"a": Item(FrameSettings(quarter_turns=5))}),
                       (ROLL, {"a": Item(FrameSettings(center_px=(float("nan"), 0)))})):
        with pytest.raises(SettingsSaveError):
            s.save(roll, item)
    assert Sidecar(folder).load().items == ITEMS
