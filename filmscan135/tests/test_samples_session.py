"""実写のフォルダで、画面の操作と同じ手順を RollSession で行う(設計書11.4の3、4)"""

import shutil
import time
from dataclasses import replace

import pytest
import samples

from filmscan135.app.roll_session import Category, RollSession
from filmscan135.core.models import Confidence
from filmscan135.imaging.lattice import px_to_film

pytestmark = samples.marks("samples_session")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    with samples.pool() as ex:
        x = samples.Samples(tmp_path_factory, ex)
        x.auto, x.manual = x.decide_all(ex), x.decide_all(ex, samples.manual_centers())
        yield x


def opened(data, folder):
    s = RollSession(folder)
    for p in s.start_analysis():
        s.add_analysis(s.number, replace(samples.load(data.work, p.stem), path=p))
    job = s.settle_job()
    start = time.perf_counter()
    result = job.run()
    print(f"ロール値と最終決定 {len(s.names)}枚 {time.perf_counter() - start:.1f}秒")
    s.finish_analysis(job, result)
    return s


def positions(box):
    return [box.left.mid, box.right.mid, box.top.mid, box.bottom.mid]


@pytest.mark.parametrize("i", range(4))
def test_whole_folder(data, tmp_path, local_data, i):
    key, names = sorted(data.rolls_of.items())[i]
    folder = tmp_path / key
    folder.mkdir()
    for n in names:  # 設定を書くので、写しで試す
        shutil.copy(data.frames[n].path, folder)
    s = opened(data, folder)
    assert s.roll == data.rolls[key] and s.names == [f"{n}.HEIC" for n in names]
    for n in names:
        assert s.frame(f"{n}.HEIC").decision == data.auto[n]
        review = data.auto[n].confidence in (Confidence.REVIEW, Confidence.FAILED)
        assert (s.category(f"{n}.HEIC") is Category.REVIEW) == review

    # 要確認のコマを順に開き、確定していく
    count, name = s.counts()[Category.REVIEW], s.next_review(s.names[-1])
    done = []
    while name is not None:
        if name == "IMG_0516.HEIC":  # 自動では枠がずれている。正しい中心に最も近い候補へ動かす
            a = s.analysis(name)
            u = float(px_to_film(a.map, samples.manual_centers()["IMG_0516"])[0, 0])
            for job in s.jobs(name):
                s.finish_decision(job, job.run())
            assert s.move(name, min(s.candidates(name), key=lambda x: abs(x - u)))
            assert positions(s.box(name)) == pytest.approx(positions(data.manual["IMG_0516"].box), abs=0.02)
        assert s.approve(name)
        done.append(name)
        name = s.next_review(name)
    assert len(done) == count and s.counts()[Category.APPROVED] == count
    assert len(s.export_plan(include_unreviewed=False).jobs) == len(names)

    s.save()
    t = opened(data, folder)
    assert [t.settings(n) for n in t.names] == [s.settings(n) for n in s.names]
    assert [t.box(n) for n in t.names] == [s.box(n) for n in s.names]
    assert t.unapproved == t.replaced == [] and t.counts() == s.counts()
