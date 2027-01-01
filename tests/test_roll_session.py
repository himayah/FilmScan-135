"""コマの状態と操作(GUI設計書4章、6.2、本体編8.1)。写真の代わりに、合成した帯の解析結果を渡す"""

import json
from dataclasses import replace
from pathlib import Path

import film
import numpy as np
import pytest
from film import Film, film_map

from filmscan135.app import roll_session, strips
from filmscan135.app.roll_session import Category, RollSession
from filmscan135.core.exceptions import SettingsSaveError
from filmscan135.core.models import Confidence, EdgeSource, FrameSettings, RollSettings, ToneSettings
from filmscan135.imaging import constants as C
from filmscan135.imaging.lattice import px_to_film
from filmscan135.imaging.roll import mixed_film

pytestmark = pytest.mark.usefixtures("local_data")

HIGH1, HIGH2, TURNED, WEAK, GUESS, NOHOLE, HIGH3, BAD = NAMES = [f"IMG_{i}.png" for i in range(1, 9)]
QUAD = [(10, 10), (400, 12), (398, 280), (12, 279)]
TWISTED = [QUAD[0], QUAD[2], QUAD[1], QUAD[3]]


@pytest.fixture(scope="module")
def analyses():
    turned = Film(center=-1.0, top=C.ROW_GAP - 26.45, bottom=C.ROW_GAP - 1.60)
    films = {HIGH1: Film(), HIGH2: Film(center=1.05), TURNED: turned, WEAK: Film(left_step=0, right_step=0),
             GUESS: Film(left_step=0), HIGH3: Film(center=0.95)}
    found = {n: film.analysis(f, n) for n, f in films.items()}
    found[NOHOLE] = replace(film.failed(NOHOLE), size=(800, 600))
    found[BAD] = film.failed(BAD)
    return found


@pytest.fixture
def folder(tmp_path):
    p = tmp_path / "ロール"
    p.mkdir()
    for n in NAMES:
        (p / n).write_bytes(b"photo")
    return p


def analyze(s, analyses, names=None):
    for path in s.start_analysis():
        if names is None or path.name in names:
            assert s.add_analysis(s.number, replace(analyses[path.name], path=path))
    job = s.settle_job()
    assert s.finish_analysis(job, job.run())
    return s


def compute(s):
    for job in s.pending_jobs():
        assert s.finish_decision(job, job.run())


def opened(folder, analyses):
    return analyze(RollSession(folder), analyses)


@pytest.fixture
def s(folder, analyses):
    x = opened(folder, analyses)
    yield x
    x.close()


def edges(s, name):
    b = s.box(name)
    return np.array([b.left.mid, b.right.mid, b.top.mid, b.bottom.mid])


def reopened(s, folder, analyses):
    s.save()
    return opened(folder, analyses)


# ---------------------------------------------------------------- 解析と区分


def test_analysis_from_start_to_end(folder, analyses):
    s = RollSession(folder)
    assert s.names == NAMES and s.not_analyzed == NAMES and not s.ready
    assert set(map(s.category, NAMES)) == {Category.NOT_ANALYZED}
    assert [p.name for p in s.start_analysis()] == NAMES
    assert s.add_analysis(s.number, analyses[HIGH1])
    assert set(map(s.category, NAMES)) == {Category.ANALYZING}  # ロール値が決まるまで、区分は出さない
    assert s.box(HIGH1) is analyses[HIGH1].box0 and s.box(HIGH2) is None and s.frame(HIGH1) is None
    # 枠と向きの操作、書き出しはできない。裏返し、書き出さない、明るさはできる
    assert not (s.move(HIGH1, 5) or s.step(HIGH1, 1) or s.set_edge(HIGH1, "L", 1) or s.approve(HIGH1) or s.reset(HIGH1)
                or s.rotate(NAMES, 1) or s.rotate_rest(HIGH1) or s.set_quad(HIGH1, QUAD) or s.can_export or s.jobs(HIGH1))
    assert s.set_roll(mirror=True) and s.set_exclude([HIGH2], True) and s.set_tone([HIGH2], ToneSettings(1.5))
    for n in NAMES[1:]:
        s.add_analysis(s.number, analyses[n])
    job = s.settle_job()
    assert s.finish_analysis(job, job.run()) and s.ready and s.can_export
    assert s.roll.turned == (TURNED,) and s.roll.phi == pytest.approx(1.0, abs=0.03) and not mixed_film(s.roll)
    assert {n: s.category(n) for n in NAMES} == {
        HIGH1: Category.AUTO, HIGH2: Category.EXCLUDED, TURNED: Category.AUTO, WEAK: Category.REVIEW,
        GUESS: Category.ESTIMATED, NOHOLE: Category.REVIEW, HIGH3: Category.AUTO, BAD: Category.REVIEW}
    assert s.counts()[Category.REVIEW] == 3 and s.counts()[Category.MANUAL] == 0


def test_categories_in_order(s):
    """4.1の表。上の行ほど優先する"""
    s.set_edge(GUESS, "T", 0.2)
    assert s.category(GUESS) is Category.MANUAL  # 5 は 6 より先
    s.move(HIGH1, s.candidates(HIGH1)[0])
    assert s.category(HIGH1) is Category.MANUAL
    s.step(WEAK, 1)
    compute(s)
    s.set_edge(WEAK, "L", 0.5)
    assert s.category(WEAK) is Category.REVIEW  # 枠を動かしただけでは要確認のまま(4 は 5 より先)
    assert s.approve(WEAK) and s.category(WEAK) is Category.APPROVED
    s.set_exclude([WEAK], True)
    assert s.category(WEAK) is Category.EXCLUDED  # 2 は 3 より先
    s.set_exclude([WEAK], False)
    assert s.category(WEAK) is Category.APPROVED
    s.reset(WEAK)
    assert s.category(WEAK) is Category.REVIEW
    s.start_analysis()
    assert set(map(s.category, NAMES)) == {Category.ANALYZING}


def test_category_ignores_the_decision_at_the_manual_position(s):
    """区分は、手動の位置を除いた自動判定で決める。動かした先で四辺が合っても、確定するまでは要確認"""
    for name, confidence, category in ((WEAK, Confidence.HIGH, Category.REVIEW), (HIGH1, Confidence.REVIEW, Category.MANUAL)):
        s.step(name, 1)
        job = s.pending_jobs()[0]
        s.finish_decision(job, replace(job.run(), confidence=confidence))
        assert s.frame(name).decision.confidence is confidence and s.category(name) is category
    assert s.export_plan(include_unreviewed=False).unreviewed[0] == WEAK


def test_who_can_be_approved(s):
    assert [n for n in NAMES if s.can_approve(n)] == [WEAK, GUESS]
    assert not s.approve(HIGH1) and not s.settings(HIGH1).approved
    s.set_edge(HIGH1, "R", -0.1)
    assert s.can_approve(HIGH1) and s.approve(HIGH1) and not s.can_approve(HIGH1)
    s.set_exclude([GUESS], True)
    assert not s.can_approve(GUESS)


def test_stop_and_resume(folder, analyses):
    s = RollSession(folder)
    analyze(s, analyses, [HIGH1, HIGH2, HIGH3, WEAK])
    assert s.not_analyzed == [TURNED, GUESS, NOHOLE, BAD] and s.can_export
    assert s.category(TURNED) is Category.NOT_ANALYZED and s.roll.turned == ()
    assert s.rotate(NAMES, 1) and s.settings(TURNED).quarter_turns is None  # 自動の向きが分からないコマは回さない
    assert not s.rotate([TURNED], 1) and not s.set_edge(TURNED, "L", 1) and not s.set_quad(TURNED, QUAD)
    s.step(WEAK, 1)
    old = s.pending_jobs()[0]
    plan = s.export_plan if s.can_export else None
    assert plan is None  # 再判定が終わるまで書き出せない
    with pytest.raises(RuntimeError):
        s.export_plan(include_unreviewed=True)

    before = s.settle_job()
    result = before.run()
    analyze(s, analyses)
    assert not s.not_analyzed and s.roll.turned == (TURNED,)
    assert not s.is_pending(WEAK) and not s.finish_decision(old, old.run())  # 前のロール値での判定は受け取らない
    s.start_analysis()
    assert not s.finish_analysis(before, result)  # 中止した回の結果で、再開した解析を終わらせない
    assert s.analyzing


def test_result_after_the_end_is_not_lost(folder, analyses):
    """中止して計算を始めた後に届いた結果は受け取らず、未解析として数える。再開すれば解析される"""
    s = RollSession(folder)
    s.start_analysis()
    for n in NAMES[:-2]:
        s.add_analysis(s.number, analyses[n])
    job = s.settle_job()
    assert not s.add_analysis(s.number, analyses[HIGH3])
    s.finish_analysis(job, job.run())
    assert s.not_analyzed == [HIGH3, BAD] == [n for n in NAMES if s.category(n) is Category.NOT_ANALYZED]
    analyze(s, analyses)
    assert s.not_analyzed == [] and s.category(HIGH3) is Category.AUTO


def test_photo_not_analyzed_keeps_its_settings(s, folder, analyses):
    settings, _ = moved_and_approved(s, folder)
    t = analyze(RollSession(folder), analyses, [HIGH1, HIGH2, HIGH3])
    assert not t.reset(WEAK) and not t.approve(WEAK) and not t.step(WEAK, 1)
    assert t.settings(WEAK) == settings and not t.needs_save


def test_undo_during_the_analysis(s):
    """解析中に戻せるのは、解析中でも変えられる項目だけ"""
    s.rotate([HIGH1], 1)
    s.set_exclude([HIGH1], True)
    s.start_analysis()
    assert s.can_undo and s.undo() == [HIGH1] and s.can_redo and s.redo() == [HIGH1]
    s.undo()
    assert not s.can_undo and s.undo() == [] and s.turns(HIGH1) == 1
    job = s.settle_job()
    s.finish_analysis(job, job.run())
    assert s.undo() == [HIGH1] and s.can_redo
    s.start_analysis()
    assert not s.can_redo and s.redo() == [] and s.turns(HIGH1) == 0


def test_output_folder_that_cannot_be_used(folder, analyses):
    """設定ごと書き出し先へ写したフォルダを開いた、など。既定の場所に戻し、書き出せるようにする"""
    (folder / "filmscan135.json").write_text(json.dumps({
        "schema_version": 2, "app": "filmscan135", "saved_at": "2026-12-27T10:00:00.000+09:00",
        "roll_settings": {"mirror": True, "output_dir": str(folder)}, "frames": {}}), "utf-8")
    s = opened(folder, analyses)
    assert s.roll_settings == RollSettings(mirror=True)
    assert s.export_plan(include_unreviewed=False).jobs[0].dst.parent == folder / "positive"


def test_nothing_analyzed(folder, analyses):
    s = analyze(RollSession(folder), analyses, [])
    assert s.ready and set(map(s.category, NAMES)) == {Category.NOT_ANALYZED}
    assert s.export_plan(include_unreviewed=True).jobs == []


def test_one_failure_does_not_stop_the_others(folder, analyses, monkeypatch, caplog):
    real = roll_session.decide

    def decide(a, *rest):
        if a.frame_id == HIGH2:
            raise FloatingPointError("計算の失敗")
        return real(a, *rest)

    monkeypatch.setattr(roll_session, "decide", decide)
    s = opened(folder, analyses)
    assert s.frame(HIGH2).auto.confidence is Confidence.FAILED and s.category(HIGH1) is Category.AUTO
    assert "計算の失敗" in caplog.text
    assert s.jobs(HIGH2) == [] and not s.move(HIGH2, 5) and not s.step(HIGH2, 1)
    assert not s.can_approve(HIGH2) and s.set_quad(HIGH2, QUAD) and s.approve(HIGH2)


def fail_for(monkeypatch, when):
    real = roll_session.decide

    def decide(a, roll, settings):
        if when(a, settings):
            raise MemoryError("一時的な失敗")
        return real(a, roll, settings)

    monkeypatch.setattr(roll_session, "decide", decide)


def moved_and_approved(s, folder):
    s.step(WEAK, 1)
    compute(s)
    s.approve(WEAK)
    s.save()
    return s.settings(WEAK), (folder / "filmscan135.json").read_bytes()


@pytest.mark.parametrize("manual", [True, False])
def test_temporary_failure_keeps_the_approval(s, folder, analyses, monkeypatch, manual):
    """判定の計算が一時的に失敗しても、確定は消えない。ただし、確かめられない間は要確認として扱う"""
    settings, saved = moved_and_approved(s, folder)
    with monkeypatch.context() as m:
        fail_for(m, lambda a, x: a.frame_id == WEAK and (x.center_px is not None) == manual)
        t = opened(folder, analyses)
        compute(t)  # 手動の位置なら、もう一度試す。それも失敗する
        assert t.can_export and t.settings(WEAK) == settings and not t.needs_save and t.unapproved == []
        assert t.category(WEAK) is Category.REVIEW and t.next_review(HIGH1) == WEAK and not t.can_approve(WEAK)
        assert t.box(WEAK) is None and WEAK in t.export_plan(include_unreviewed=True).no_frame
        t.save()
    assert (folder / "filmscan135.json").read_bytes() == saved
    if manual:  # コマを開き直すと、もう一度計算する
        job = t.jobs(WEAK)[0]
        assert job.center == settings.center_px and t.finish_decision(job, job.run())
    else:
        t.reanalyze()
        analyze(t, analyses)
    assert t.category(WEAK) is Category.APPROVED and t.box(WEAK) == s.box(WEAK)


def test_failed_position_is_tried_again(s, monkeypatch):
    with monkeypatch.context() as m:
        fail_for(m, lambda a, x: x.center_px is not None)
        s.step(HIGH1, 1)
        compute(s)
        assert not s.pending_jobs() and s.box(HIGH1) is None and not s.can_approve(HIGH1)
        assert s.category(HIGH1) is Category.REVIEW and s.next_review(BAD) == HIGH1  # 枠がないので、手動調整ではない
        other = s.jobs(HIGH1)[1]
        assert s.finish_decision(other, other.run()) and s.box(HIGH1) is None
    s.set_tone([HIGH1], ToneSettings(1.5))
    compute(s)
    assert s.box(HIGH1) is not None and s.can_approve(HIGH1) and s.category(HIGH1) is Category.MANUAL


def test_strips_in_files(folder, analyses, monkeypatch, local_data):
    memory = opened(folder, analyses)
    monkeypatch.setattr(strips, "IN_MEMORY", 5)
    s = opened(folder, analyses)
    assert len(list((local_data / "cache").rglob("*.npy"))) == 6 and s.analysis(HIGH1).strip is None
    assert s.roll == memory.roll
    for x in (s, memory):
        x.step(WEAK, 1)
        compute(x)
    assert all(s.frame(n).decision == memory.frame(n).decision for n in NAMES)
    job = s.jobs(HIGH1)[0]
    s.reanalyze()
    assert not list((local_data / "cache").rglob("*.npy"))
    assert not s.finish_decision(job, job.run())  # 閉じた後の計算は、例外にせず捨てる
    s.close()


def test_closed_folder_is_not_computed(folder, analyses, monkeypatch):
    """帯をメモリに置いていても、閉じたフォルダの残りの計算に時間をかけない"""
    s = opened(folder, analyses)
    settling, deciding, calls = s.settle_job(), s.jobs(HIGH1)[0], []
    monkeypatch.setattr(roll_session, "decide", lambda *a: calls.append(a))
    s.close()
    assert deciding.run() is None and settling.run() and not calls


# ---------------------------------------------------------------- 操作(4.2の表)


def check_undo(s, name, operate, changed, approved_after):
    """操作で変わる項目、approved の付け外し、元に戻す・やり直す"""
    before = s.settings(name)
    assert operate()
    compute(s)
    after, box = s.settings(name), s.box(name)
    assert {k for k in vars(before) if getattr(before, k) != getattr(after, k)} - {"approved", "approved_edges_px"} == changed
    assert after.approved is approved_after
    assert s.undo() == [name]
    compute(s)
    assert s.settings(name) == before
    assert s.redo() == [name]
    compute(s)
    assert s.settings(name) == after and s.box(name) == box


@pytest.fixture
def approved(s):
    s.set_edge(WEAK, "B", 0.1)
    assert s.approve(WEAK)
    return s


def test_move_drops_edges_and_approval(approved):
    s = approved
    check_undo(s, WEAK, lambda: s.step(WEAK, -1), {"center_px", "edge_offset_mm"}, False)
    assert s.settings(WEAK).edge_offset_mm == {}


def test_edge_drops_approval(approved):
    check_undo(approved, WEAK, lambda: approved.set_edge(WEAK, "L", -0.4), {"edge_offset_mm"}, False)


def test_reset_drops_approval(approved):
    check_undo(approved, WEAK, lambda: approved.reset(WEAK), {"edge_offset_mm"}, False)
    assert not approved.reset(WEAK)


def test_approve_can_be_undone(s):
    check_undo(s, WEAK, lambda: s.approve(WEAK), set(), True)
    assert len(s.settings(WEAK).approved_edges_px) == 4


@pytest.mark.parametrize("change, operate", [
    ("quarter_turns", lambda s: s.rotate([WEAK], 1)),
    ("tone", lambda s: s.set_tone([WEAK], ToneSettings(1.8, 0.1, -0.1))),
    ("exclude", lambda s: s.set_exclude([WEAK], True)),
])
def test_others_keep_approval(approved, change, operate):
    check_undo(approved, WEAK, lambda: operate(approved), {change}, True)


def test_quad(s):
    assert not s.set_quad(HIGH1, QUAD) and not s.set_quad(BAD, QUAD)  # 枠があるコマと、読めない写真には指定できない
    assert not s.can_approve(NOHOLE)
    check_undo(s, NOHOLE, lambda: s.set_quad(NOHOLE, TWISTED), {"quad_px"}, False)
    assert not s.can_approve(NOHOLE)  # ねじれた四隅では確定できない
    s.set_quad(NOHOLE, QUAD)
    check_undo(s, NOHOLE, lambda: s.approve(NOHOLE), set(), True)
    check_undo(s, NOHOLE, lambda: s.set_quad(NOHOLE, [(11, 10), *QUAD[1:]]), {"quad_px"}, False)
    check_undo(s, NOHOLE, lambda: s.reset(NOHOLE), {"quad_px"}, False)
    with pytest.raises(ValueError):
        s.set_quad(NOHOLE, QUAD[:3])


def test_no_change_is_not_a_step(s):
    assert s.set_tone([HIGH1], ToneSettings()) is s.set_exclude(NAMES, False) is s.reset(HIGH1) is False
    assert s.rotate([HIGH1], 4) and s.settings(HIGH1).quarter_turns == 0  # 手で0にしたことは残す
    s.undo()
    assert not s.can_undo and s.undo() == []
    s.save()
    assert s.move(HIGH1, 1.0) and not s.move(HIGH1, 1.0)


def test_rotation(s):
    assert [s.turns(n) for n in NAMES] == [0, 0, 2, 0, 0, 0, 0, 0]
    s.rotate([HIGH1, TURNED], 1)
    assert (s.settings(HIGH1).quarter_turns, s.settings(TURNED).quarter_turns) == (1, 3)
    assert s.undo() == [HIGH1, TURNED]  # まとめて1手
    assert s.settings(TURNED).quarter_turns is None and s.turns(TURNED) == 2
    s.rotate([TURNED], -2)
    s.move(TURNED, s.candidates(TURNED)[0])
    compute(s)
    assert s.turns(TURNED) == 0  # 手で決めた回数は、枠を動かしても変わらない


def test_moving_does_not_change_the_automatic_turn(s):
    s.step(TURNED, 1)
    job = s.pending_jobs()[0]
    s.finish_decision(job, replace(job.run(), turned=False))  # 動かした位置では、逆向きでないと判定された
    assert not s.frame(TURNED).decision.turned and s.turns(TURNED) == 2


def test_rotate_rest(s):
    s.rotate([HIGH3], 3)
    s.rotate([HIGH2], 1)
    assert s.rotate_rest(HIGH2)
    assert [s.turns(n) for n in NAMES] == [0, 1, 3, 1, 1, 1, 1, 1]  # 逆向きのコマは、自動の2に足して3
    s.undo()
    assert [s.turns(n) for n in NAMES] == [0, 1, 2, 0, 0, 0, 3, 0]
    s.rotate([TURNED], 1)
    s.rotate_rest(TURNED)
    assert [s.turns(n) for n in NAMES] == [0, 1, 3, 1, 1, 1, 1, 1]  # 逆向きのコマから始めても同じ
    assert not s.rotate_rest(BAD)


def test_tone_to_all_and_limits(s):
    s.set_tone([HIGH1], ToneSettings(9.0, -1.0, 1.0))
    assert s.settings(HIGH1).tone == ToneSettings(2.4, -0.2, 0.6)
    assert s.tone_to_all(HIGH1) and {s.settings(n).tone.gamma for n in NAMES} == {2.4}
    assert len(s.undo()) == len(NAMES) - 1 and s.settings(BAD).tone == ToneSettings()
    mine = ToneSettings(1.0)
    s.set_tone([HIGH2, HIGH3], mine)
    mine.gamma = 2.0  # 渡した側で書き換えても、影響しない
    assert s.settings(HIGH2).tone.gamma == 1.0 and s.settings(HIGH2).tone is not s.settings(HIGH3).tone


def test_edge_limits(s):
    s.set_edge(HIGH1, "L", -9)
    assert s.settings(HIGH1).edge_offset_mm == {"L": -3.0}
    b, auto = s.box(HIGH1), s.frame(HIGH1).auto.box
    assert b.left.pos == pytest.approx(auto.left.pos - 3) and b.left.source is EdgeSource.MANUAL and b.right == auto.right
    s.set_edge(HIGH1, "L", 0)
    assert s.category(HIGH1) is Category.AUTO and s.box(HIGH1) == auto  # 元の位置に戻せば、手動ではない
    with pytest.raises(ValueError):
        s.set_edge(HIGH1, "X", 1)


def test_one_drag_is_one_step(s):
    drag = object()
    for mm in (0.1, 0.2, 0.3):
        s.set_edge(HIGH1, "L", mm, drag)
    for g in (1.1, 1.2):
        s.set_tone([HIGH1], ToneSettings(g), "明るさ1")
    s.undo()
    assert s.settings(HIGH1) == FrameSettings(edge_offset_mm={"L": 0.3})
    s.undo()
    assert s.settings(HIGH1) == FrameSettings() and not s.can_undo


def test_roll_settings_are_not_in_the_history(s, folder):
    assert s.set_roll(include_perforation=True, mirror=True) and not s.set_roll(mirror=True)
    assert not s.can_undo and s.settings(WEAK) == FrameSettings()
    with pytest.raises(ValueError):
        s.set_roll(output_dir=folder)
    for bad in (dict(jpeg_quality=100), dict(output_format="png"), dict(on_conflict="?"), dict(tiff_bit_depth=12)):
        with pytest.raises(ValueError):
            s.set_roll(**bad)
    assert s.roll_settings == RollSettings(True, True)
    s.save()
    assert not s.needs_save


# ---------------------------------------------------------------- 位置と再判定


def test_step_visits_every_position(s):
    """候補を1つずつ、行って戻れる。押し続けても、再判定を待たずに進む"""
    all_of = s.candidates(HIGH1)
    assert len(all_of) >= 7 and min(abs(u - 1.0) for u in all_of) < 0.05
    seen = []
    while s.step(HIGH1, 1):
        seen.append(round(float(px_to_film(film_map(), s.settings(HIGH1).center_px)[0, 0]), 2))
    assert seen == [round(u, 2) for u in all_of if u > 1.4]
    back = 0
    while s.step(HIGH1, -1):
        back += 1
    assert back == len(all_of) - 1 and s.is_pending(HIGH1)


def test_step_back_to_the_right_position(s):
    s.move(HIGH1, 1.0 + 2 * C.PITCH)
    for _ in range(4):  # 逆向きのコマがあるロールなので、1孔ごとに2か所ある
        assert s.step(HIGH1, -1)
    compute(s)
    assert np.abs(edges(s, HIGH1) - [-17.45, 19.45, 1.60, 26.45]).max() < 0.05  # 正しい位置に戻った


def test_approval_waits_for_the_decision(s):
    before = s.box(WEAK)
    s.step(WEAK, 1)
    assert s.is_pending(WEAK) and not s.can_approve(WEAK) and not s.approve(WEAK) and not s.can_export
    assert s.box(WEAK) == before and not s.set_edge(WEAK, "L", 0.1)  # 画面に見えているのは、まだ前の枠
    first, *others = s.jobs(WEAK)
    assert first.center == s.settings(WEAK).center_px and len(others) >= 5
    s.finish_decision(others[0], others[0].run())
    assert not s.can_approve(WEAK)  # ほかの候補の結果では、確定できるようにならない
    s.finish_decision(first, first.run())
    assert s.can_approve(WEAK) and s.box(WEAK) != before and s.can_export
    assert s.approve(WEAK)


def test_late_result_of_an_earlier_position(s):
    s.step(WEAK, 1)
    first = s.pending_jobs()[0]
    s.step(WEAK, 1)
    second = s.pending_jobs()[0]
    s.finish_decision(second, second.run())
    box = s.box(WEAK)
    s.finish_decision(first, first.run())
    assert s.box(WEAK) == box
    assert s.step(WEAK, -1) and not s.is_pending(WEAK)  # 捨てずに覚えておき、戻ったときに使う


def test_candidates_in_advance(s):
    jobs = s.jobs(WEAK)
    for j in jobs:
        s.finish_decision(j, j.run())
    assert s.jobs(WEAK) == [] and s.step(WEAK, 1) and not s.is_pending(WEAK) and s.can_approve(WEAK)
    assert s.jobs(NOHOLE) == [] and s.candidates(NOHOLE) == [] and not s.step(NOHOLE, 1) and not s.move(NOHOLE, 1)


def test_free_position(s):
    s.move(HIGH1, 1.2)  # 候補ではない位置。近くの縁に合う
    compute(s)
    assert np.abs(edges(s, HIGH1) - [-17.45, 19.45, 1.60, 26.45]).max() < 0.05
    assert not s.move(HIGH1, float("nan"))


def test_undo_to_a_position_not_yet_decided(s):
    s.step(WEAK, 1)
    s.step(WEAK, 1)
    compute(s)
    s.undo()
    assert s.is_pending(WEAK) and len(s.pending_jobs()) == 1
    s.undo()
    assert not s.is_pending(WEAK) and s.box(WEAK) == s.frame(WEAK).auto.box


# ---------------------------------------------------------------- 古い結果の見分け


def test_stamps(s):
    marks = {n: s.stamp(n) for n in NAMES}

    def stale():
        old = [n for n in NAMES if not s.is_current(marks[n])]
        marks.update({n: s.stamp(n) for n in NAMES})
        return old

    s.rotate(NAMES, 1)
    s.set_roll(mirror=True)
    s.set_exclude([HIGH1], True)
    s.approve(WEAK)
    assert stale() == []  # 計算済みの画像を並べ替えるだけ
    s.set_tone([HIGH1], ToneSettings(1.1))
    assert stale() == [HIGH1]
    s.set_edge(HIGH2, "L", 0.1)
    s.set_quad(NOHOLE, QUAD)
    assert stale() == [HIGH2, NOHOLE]
    s.undo()
    assert stale() == [NOHOLE]
    s.step(WEAK, 1)
    assert stale() == [WEAK]
    other = s.jobs(WEAK)[1]
    s.finish_decision(other, other.run())
    assert stale() == []  # ほかの候補の先読みでは、描き直さない
    compute(s)
    assert stale() == [WEAK]
    s.set_roll(include_perforation=True)
    assert stale() == NAMES
    s.reanalyze()
    assert stale() == NAMES


def test_results_of_another_folder(s, folder, analyses):
    other = opened(folder, analyses)
    assert other.number != s.number and not other.is_current(s.stamp(HIGH1))
    s.step(WEAK, 1)
    other.step(WEAK, 1)
    job = s.pending_jobs()[0]
    assert not other.finish_decision(job, job.run()) and other.is_pending(WEAK)
    fresh = RollSession(folder)
    fresh.start_analysis()
    assert not fresh.add_analysis(s.number, analyses[HIGH1])
    old = s.settle_job()
    assert not fresh.finish_analysis(old, old.run())


def test_reanalyze(s, folder, analyses):
    s.set_edge(HIGH1, "L", 0.2)
    s.rotate([HIGH3], 1)
    number = s.number
    (folder / HIGH3).unlink()
    (folder / "IMG_0.png").write_bytes(b"new")
    s.reanalyze()
    assert s.number != number and s.names[0] == "IMG_0.png" and HIGH3 not in s.names
    assert not s.can_undo and s.settings(HIGH1).edge_offset_mm == {"L": 0.2}
    assert s.category(HIGH1) is Category.NOT_ANALYZED
    analyze(s, analyses | {"IMG_0.png": replace(analyses[HIGH3], frame_id="IMG_0.png")})
    assert s.category(HIGH1) is Category.MANUAL and s.replaced == []
    (folder / HIGH3).write_bytes(b"photo")
    s.reanalyze()
    assert s.settings(HIGH3).quarter_turns == 1  # いったん消えた写真の設定も残っている


# ---------------------------------------------------------------- 次の要確認、書き出し


def test_next_review(s):
    assert s.next_review(HIGH1) == WEAK and s.next_review(WEAK) == NOHOLE and s.next_review(BAD) == WEAK
    s.set_exclude([NOHOLE, BAD], True)
    assert s.next_review(WEAK) == WEAK  # 確定せずに進もうとしたら、自分に戻る
    s.approve(WEAK)
    assert s.next_review(WEAK) is None


def test_export_plan(s):
    s.set_exclude([HIGH2], True)
    s.rotate([HIGH1], 1)
    plan = s.export_plan(include_unreviewed=False)
    assert [j.analysis.frame_id for j in plan.jobs] == [HIGH1, TURNED, GUESS, HIGH3]
    assert [j.turns for j in plan.jobs] == [1, 2, 0, 0]
    assert (plan.unreviewed, plan.no_frame, plan.excluded) == ([WEAK], [NOHOLE, BAD], [HIGH2])
    s.set_quad(NOHOLE, QUAD)
    s.step(WEAK, 1)
    compute(s)
    assert s.export_plan(include_unreviewed=False).unreviewed == [WEAK, NOHOLE]  # 動かしただけでは書き出さない
    s.approve(WEAK)
    s.approve(NOHOLE)
    plan = s.export_plan(include_unreviewed=False)
    jobs = {j.analysis.frame_id: j for j in plan.jobs}
    assert jobs[WEAK].box == s.box(WEAK) and jobs[NOHOLE].quad_px == QUAD and plan.unreviewed == []


# ---------------------------------------------------------------- 保存(本体編8.1)


def test_everything_survives_a_restart(s, folder, analyses):
    assert not s.needs_save
    s.save()
    assert not (folder / "filmscan135.json").exists()  # 開いただけでは作らない
    s.step(WEAK, 1)
    compute(s)
    s.set_edge(WEAK, "R", 0.2)
    s.approve(WEAK)
    s.rotate([TURNED], 2)  # 自動の2を、手で0に
    s.set_quad(NOHOLE, QUAD)
    s.approve(NOHOLE)
    s.set_tone([HIGH1], ToneSettings(1.3, 0.1))
    s.set_exclude([BAD], True)
    s.set_roll(mirror=True, include_perforation=True)
    assert s.needs_save
    t = reopened(s, folder, analyses)
    assert not s.needs_save and not t.needs_save and t.roll_settings == s.roll_settings
    assert [t.settings(n) for n in NAMES] == [s.settings(n) for n in NAMES]
    assert t.settings(TURNED).quarter_turns == 0 == t.turns(TURNED)
    assert [t.box(n) for n in NAMES] == [s.box(n) for n in NAMES]
    assert t.category(WEAK) is t.category(NOHOLE) is Category.APPROVED
    assert t.replaced == t.unapproved == [] and not t.can_undo


def test_settings_of_missing_photos_are_kept(s, folder, analyses):
    s.rotate([HIGH1], 1)
    s.save()
    data = json.loads((folder / "filmscan135.json").read_text("utf8"))["frames"][HIGH1]
    (folder / HIGH1).rename(folder.parent / HIGH1)
    t = opened(folder, analyses)
    t.set_exclude([HIGH2], True)
    t.save()
    assert json.loads((folder / "filmscan135.json").read_text("utf8"))["frames"][HIGH1] == data
    (folder.parent / HIGH1).rename(folder / HIGH1)
    assert opened(folder, analyses).turns(HIGH1) == 1


def shifted(a, holes):
    """格子の原点を holes 個ずらして解析した結果"""
    d = holes * C.PITCH
    m = a.map.H @ np.array([[1, 0, d], [0, 1, 0], [0, 0, 1.0]])
    b = a.box0
    box = replace(b, left=replace(b.left, pos=b.left.pos - d), right=replace(b.right, pos=b.right.pos - d))
    return replace(a, map=replace(a.map, H=m), u0=a.u0 - d, u1=a.u1 - d, visible=(a.visible[0] - d, a.visible[1] - d),
                   coarse_c=a.coarse_c - d, box0=box)


def test_saved_position_does_not_depend_on_the_origin(s, folder, analyses):
    s.step(WEAK, 1)
    compute(s)
    s.set_edge(WEAK, "L", 0.3)
    s.approve(WEAK)
    s.save()
    t = opened(folder, analyses | {WEAK: shifted(analyses[WEAK], 1)})
    assert edges(t, WEAK) == pytest.approx(edges(s, WEAK) - [C.PITCH, C.PITCH, 0, 0], abs=0.03)
    assert t.category(WEAK) is Category.APPROVED and t.unapproved == []


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
@pytest.mark.parametrize("mm, kept", [(0.27, True), (-0.27, True), (0.33, False), (-0.33, False)])
def test_approval_is_dropped_when_the_frame_moved(s, folder, analyses, monkeypatch, side, mm, kept):
    s.approve(GUESS)
    s.save()
    real = roll_session.decide

    def decide(*args):
        d = real(*args)
        if d.box is None:
            return d
        return replace(d, box=replace(d.box, **{side: replace(e := getattr(d.box, side), pos=e.pos + mm)}))

    monkeypatch.setattr(roll_session, "decide", decide)
    t = opened(folder, analyses)
    assert t.settings(GUESS).approved is kept and t.unapproved == ([] if kept else [GUESS]) and t.needs_save is not kept
    assert (t.settings(GUESS).approved_edges_px is None) is not kept


def test_approval_without_a_frame(s, folder, analyses):
    """枠を確かめられないコマは要確認にし、設定は残す。四隅で確定したコマに枠が見つかったら、確定を外す"""
    s.approve(WEAK)
    s.set_quad(NOHOLE, QUAD)
    s.approve(NOHOLE)
    s.save()
    t = opened(folder, analyses | {WEAK: analyses[NOHOLE], NOHOLE: analyses[HIGH1]} | {
        WEAK: replace(analyses[NOHOLE], frame_id=WEAK, size=(3000, 1500)),
        NOHOLE: replace(analyses[HIGH1], frame_id=NOHOLE, size=(800, 600))})
    assert t.unapproved == [NOHOLE] and t.replaced == []
    assert t.settings(WEAK) == s.settings(WEAK) and t.category(WEAK) is Category.REVIEW
    assert t.frame(NOHOLE).settings.quad_px is None and t.settings(NOHOLE).quad_px == QUAD
    assert t.export_plan(include_unreviewed=False).no_frame == [WEAK, BAD]
    t.set_quad(WEAK, QUAD)
    assert not t.settings(WEAK).approved and t.approve(WEAK) and t.category(WEAK) is Category.APPROVED


def test_automatic_changes_do_not_come_back_by_undo(s, folder, analyses, monkeypatch):
    """自動的に外れた確定を、やり直しで復活させない"""
    s.approve(GUESS)
    s.set_exclude([GUESS], True)
    real = roll_session.decide
    monkeypatch.setattr(roll_session, "decide", lambda *a: (d := real(*a)) and (
        d if d.box is None else replace(d, box=replace(d.box, left=replace(d.box.left, pos=d.box.left.pos + 1)))))
    analyze(s, analyses)
    assert s.unapproved == [GUESS]
    s.undo()
    assert not s.settings(GUESS).approved and not s.settings(GUESS).exclude
    s.undo()
    s.redo()
    assert not s.settings(GUESS).approved


def prepared(s):
    s.step(WEAK, 1)
    compute(s)
    s.set_edge(WEAK, "L", 0.1)
    s.approve(WEAK)
    s.rotate([WEAK], 1)
    s.set_tone([WEAK], ToneSettings(1.2))
    s.set_quad(NOHOLE, QUAD)
    s.approve(NOHOLE)
    s.save()
    return s.settings(WEAK), s.settings(NOHOLE)


def test_replaced_photo_of_the_same_size(s, folder, analyses):
    weak, nohole = prepared(s)
    for n in (HIGH1, WEAK, NOHOLE):
        (folder / n).write_bytes(b"another photo")
    t = opened(folder, analyses)
    assert t.replaced == [WEAK, NOHOLE]  # 設定のないコマは知らせない
    assert t.settings(WEAK) == replace(weak, approved=False, approved_edges_px=None)
    assert t.settings(NOHOLE) == replace(nohole, approved=False)
    assert t.needs_save and reopened(t, folder, analyses).replaced == []  # 知らせるのは1回


def test_resuming_keeps_what_to_check(s, folder, analyses):
    """中止して再開しても、確かめてもらうコマを忘れない。すべて解析し直すときは、数え直す"""
    prepared(s)
    for n in (WEAK, NOHOLE):
        (folder / n).write_bytes(b"another photo")
    t = analyze(RollSession(folder), analyses, [HIGH1, HIGH2, WEAK])
    assert t.replaced == [WEAK]
    t.unapproved.append(HIGH1)
    analyze(t, analyses)
    assert t.replaced == [WEAK, NOHOLE] and t.unapproved == [HIGH1]
    t.reanalyze()
    assert t.replaced == [] and t.unapproved == []


def test_discarding_keeps_what_to_check(s, folder, analyses):
    """ロール値の計算に失敗したとき。フォルダを読めなくても始める前に戻り、外した確定の知らせも失わない"""
    weak, _ = prepared(s)
    (folder / WEAK).write_bytes(b"another photo")
    t = RollSession(folder)
    for path in t.start_analysis():
        t.add_analysis(t.number, analyses[path.name])
    job = t.settle_job()
    t.unapproved.append(HIGH1)
    away = folder.rename(folder.with_name("外したメモリ"))
    t.discard_analysis()
    assert not t.analyzing and t.not_analyzed == NAMES and not t.finish_analysis(job, job.run())
    away.rename(folder)
    (folder / WEAK).write_bytes(b"yet another photo")  # もう一度違っても、同じコマは1回だけ挙げる
    analyze(t, analyses)
    assert t.replaced == [WEAK] and t.unapproved == [HIGH1]
    assert t.settings(WEAK) == replace(weak, approved=False, approved_edges_px=None)


def test_replaced_photo_of_another_size(s, folder, analyses):
    weak, _ = prepared(s)
    t = opened(folder, analyses | {n: replace(analyses[n], size=(1500, 3000)) for n in (WEAK, NOHOLE)})
    assert t.replaced == [WEAK, NOHOLE]
    assert t.settings(WEAK) == FrameSettings(quarter_turns=1, tone=weak.tone) and t.settings(NOHOLE) == FrameSettings()


def test_unreadable_photo_keeps_its_settings(s, folder, analyses):
    weak, _ = prepared(s)
    (folder / WEAK).write_bytes(b"broken")
    t = opened(folder, analyses | {WEAK: replace(analyses[BAD], frame_id=WEAK)})
    assert t.replaced == [] and t.settings(WEAK) == weak and t.category(WEAK) is Category.REVIEW
    t.set_exclude([HIGH1], True)
    t.save()
    (folder / WEAK).write_bytes(b"photo")
    t = opened(folder, analyses)
    assert t.replaced == [] and t.settings(WEAK) == weak and t.category(WEAK) is Category.APPROVED


def test_settings_changed_before_the_photo_is_checked(s, folder, analyses):
    """解析が届く前の操作を元に戻しても、差し替えで外した位置は復活しない"""
    prepared(s)
    t = RollSession(folder)
    t.start_analysis()
    t.set_exclude([WEAK], True)
    for n in NAMES:
        a = analyses[n]
        t.add_analysis(t.number, replace(a, size=(9, 9)) if n == WEAK else a)
    t.undo()
    assert t.settings(WEAK).center_px is None and not t.settings(WEAK).approved


@pytest.mark.parametrize("content, too_new", [
    ("{", False), ('{"schema_version": 5, "app": "filmscan135", "frames": 1}', True)])
def test_unreadable_settings_are_not_overwritten(folder, analyses, content, too_new):
    path = folder / "filmscan135.json"
    path.write_text(content, "utf8")
    s = opened(folder, analyses)
    assert s.settings_too_new is too_new and s.can_save is not too_new
    s.approve(WEAK)
    s.set_roll(mirror=True)
    assert s.needs_save is not too_new
    s.save()
    left = [p for p in folder.iterdir() if p.name not in NAMES and p.read_text("utf8") == content]
    assert left == ([path] if too_new else list(s.settings_kept)) and len(left) == 1


def test_failed_save_is_tried_again(s, folder, monkeypatch):
    s.rotate([HIGH1], 1)

    def fail(*_):
        raise SettingsSaveError("書けない")

    with monkeypatch.context() as m:
        m.setattr(s._sidecar, "save", fail)
        with pytest.raises(SettingsSaveError):
            s.save()
    assert s.needs_save
    s.save()
    assert not s.needs_save and (folder / "filmscan135.json").exists()


def test_missing_folder(tmp_path):
    with pytest.raises(OSError):
        RollSession(tmp_path / "ない")
    (tmp_path / "空").mkdir()
    s = RollSession(tmp_path / "空")
    assert s.names == [] and isinstance(s.folder, Path)


def test_does_not_import_gui():
    import subprocess
    import sys
    code = "import sys, filmscan135.app.roll_session; sys.exit(any(m.startswith('PySide6') for m in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
