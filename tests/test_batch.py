"""並列数、書き出すコマの選び方、子プロセス、CLI(設計書6章、8.2、11.1)"""

import logging
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from threading import Event

import film
import numpy as np
import pytest
import synth
from PIL import Image
from synth import Scene

from filmscan135 import cli
from filmscan135.app import batch, roll_session, strips
from filmscan135.app.batch import (
    ExportStatus,
    Frame,
    Workers,
    export_names,
    free_memory_gb,
    output_folder,
    plan_export,
    worker_count,
)
from filmscan135.core.exceptions import WorkerError
from filmscan135.app.strips import StripStore
from filmscan135.core.models import (
    Confidence,
    EdgeCurve,
    EdgeSource,
    FrameBox,
    FrameDecision,
    FrameSettings,
    RollSettings,
    RollValues,
)
from filmscan135.imaging.loader import list_images

pytestmark = pytest.mark.usefixtures("local_data")


def test_worker_count():
    assert worker_count(2, 24) == 1
    assert worker_count(0.3, 24) == 1
    assert worker_count(8, 4) == 3
    assert worker_count(64, 24) == 8
    assert worker_count(64, 1) == 1
    assert 0 < free_memory_gb() < 4096


# ---------------------------------------------------------------- 写真の一覧と名前


def test_list_images(tmp_path):
    for n in ("IMG_10.heic", "img_9.JPG", "IMG_2.tif", "メモ.txt", "filmscan135.json"):
        (tmp_path / n).touch()
    (tmp_path / "positive").mkdir()
    (tmp_path / "positive" / "IMG_1.jpg").touch()
    (tmp_path / "フォルダ.jpg").mkdir()
    assert [p.name for p in list_images(tmp_path)] == ["IMG_2.tif", "img_9.JPG", "IMG_10.heic"]


def test_export_names():
    photos = [Path(n) for n in ("IMG_1.HEIC", "img_1.jpg", "IMG_2.png")]
    assert export_names(photos, "jpeg") == {
        "IMG_1.HEIC": "IMG_1_HEIC_positive.jpg", "img_1.jpg": "img_1_jpg_positive.jpg", "IMG_2.png": "IMG_2_positive.jpg"}
    assert export_names([Path("a.b.tif")], "tiff") == {"a.b.tif": "a.b_positive.tif"}
    names = export_names([Path(n) for n in ("a.png", "a.jpg", "a_png.tif", "a_jpg_x.png")], "jpeg")
    assert len({n.casefold() for n in names.values()}) == 4  # 拡張子を付けた名前が、ほかの写真と重なるとき


def test_output_folder(tmp_path):
    assert output_folder(tmp_path, RollSettings()) == tmp_path / "positive"
    assert output_folder(tmp_path, RollSettings(output_dir=tmp_path / "x")) == tmp_path / "x"
    for same in (tmp_path, tmp_path / "x" / ".."):
        with pytest.raises(ValueError):
            output_folder(tmp_path, RollSettings(output_dir=same))


def frame(name, auto, turned=False, box=True, **settings):
    e = EdgeCurve(0.0, 0.0, 0.0, 1.0, EdgeSource.MEASURED)
    b = FrameBox(e, e, e, e) if box else None
    a = replace(film.solo(name, 1.0), strip=np.zeros(3)) if box else film.failed(name)
    d = FrameDecision(b, auto, (), turned)
    moved = replace(d, confidence=Confidence.HIGH) if "center_px" in settings else d
    return Frame(a, d, moved, FrameSettings(**settings))


QUAD = [(0, 0), (30, 0), (30, 20), (0, 20)]


@pytest.mark.parametrize("include", [False, True])
def test_plan(tmp_path, include):
    frames = [
        frame("自動.png", Confidence.HIGH),
        frame("推定.png", Confidence.ESTIMATED, turned=True),
        frame("要確認.png", Confidence.REVIEW),
        frame("動かした.png", Confidence.REVIEW, center_px=(1, 1)),  # 枠を動かしただけでは、要確認のまま
        frame("確定.png", Confidence.REVIEW, approved=True, turned=True, quarter_turns=0),
        frame("失敗.png", Confidence.FAILED, box=False),
        frame("四隅.png", Confidence.FAILED, box=False, quad_px=QUAD),
        frame("四隅確定.png", Confidence.FAILED, box=False, quad_px=QUAD, approved=True, quarter_turns=3),
        frame("除外.png", Confidence.HIGH, exclude=True),
    ]
    photos = [Path(f.analysis.frame_id) for f in frames]
    plan = plan_export(tmp_path, photos, frames, RollSettings(), include_unreviewed=include)
    assert plan.excluded == ["除外.png"] and plan.no_frame == ["失敗.png"]
    assert plan.unreviewed == ["要確認.png", "動かした.png", "四隅.png"]
    turns = {j.analysis.frame_id: j.turns for j in plan.jobs}
    sure = {"自動.png": 0, "推定.png": 2, "確定.png": 0, "四隅確定.png": 3}  # 手で0にしたコマは、自動で回さない
    assert turns == (sure | {n: 0 for n in plan.unreviewed} if include else sure)
    assert all(j.analysis.strip is None for j in plan.jobs)  # 帯は大きいので、子プロセスへ送らない
    assert plan.jobs[0].dst == tmp_path / "positive" / "自動_positive.jpg"
    with pytest.raises(TypeError):
        plan_export(tmp_path, photos, frames, RollSettings())  # 要確認の扱いは省略できない


# ---------------------------------------------------------------- 子プロセス


@pytest.fixture(scope="module")
def roll_folder(tmp_path_factory):
    """自動で決まる3枚、縁の見えない1枚、孔のない1枚"""
    folder = tmp_path_factory.mktemp("ロール 1")
    for i, center in enumerate((1.0, 1.1, 0.9), 1):
        Image.fromarray(synth.render(Scene(frame_center=center))).save(folder / f"IMG_{i}.png", compress_level=1)
    Image.fromarray(synth.render(Scene(picture=(synth.BASE, 0.0)))).save(folder / "IMG_10.png", compress_level=1)
    Image.fromarray(np.full((600, 800), 120, np.uint8)).save(folder / "IMG_11.png")
    return folder


@pytest.fixture(scope="module")
def workers():
    with Workers(2) as w:
        yield w


def _jobs(workers, folder, out):
    photos = list_images(folder)[:3]
    frames, _ = cli._decide(sorted(workers.analyze(photos), key=lambda a: a.frame_id), StripStore(0))
    r = RollSettings(output_dir=out)
    return plan_export(folder, photos, frames, r, include_unreviewed=True).jobs, r


def test_export_and_failures(workers, roll_folder, tmp_path):
    jobs, r = _jobs(workers, roll_folder, tmp_path / "out")
    jobs[1].dst.mkdir(parents=True)  # 同じ名前のフォルダがあり、上書きできない
    r.on_conflict = "overwrite"
    got = {x.frame_id: x for x in workers.export(jobs, r)}
    assert [got[f"IMG_{i}.png"].status for i in (1, 2, 3)] == [ExportStatus.SAVED, ExportStatus.FAILED, ExportStatus.SAVED]
    assert got["IMG_2.png"].error == "書き出し先に保存できませんでした" and got["IMG_2.png"].detail
    assert got["IMG_1.png"].path == jobs[0].dst and jobs[0].dst.is_file()
    r.on_conflict = "skip"
    assert {x.status for x in workers.export(jobs, r)} == {ExportStatus.SKIPPED}


def test_pictures_for_the_contact_sheet(workers, roll_folder, tmp_path):
    """作るときだけ、縮めた画像が付く。同じ名前のファイルがあって書き出さないコマにも付く"""
    jobs, r = _jobs(workers, roll_folder, tmp_path / "out")
    assert all(x.small is None for x in workers.export(jobs, r))
    before = {p.name: p.read_bytes() for p in (tmp_path / "out").iterdir()}
    r = replace(r, on_conflict="skip", contact_sheet=True, mirror=True)
    got = {x.frame_id: x for x in workers.export([replace(jobs[0], turns=1), *jobs[1:]], r)}
    assert {x.status for x in got.values()} == {ExportStatus.SKIPPED}
    assert {p.name: p.read_bytes() for p in (tmp_path / "out").iterdir()} == before
    tall, wide = got["IMG_1.png"].small, got["IMG_2.png"].small
    assert tall.shape[0] == wide.shape[1] == 480 and tall.shape[1] == pytest.approx(320, abs=8)  # 向きも、書き出しと同じ
    with Image.open(jobs[1].dst) as im:
        plain = np.asarray(im.resize(wide.shape[::-1], Image.Resampling.BOX)).astype(float)
    assert np.abs(plain[:, ::-1] - wide).mean() < 2 < np.abs(plain - wide).mean()  # 裏返し


def test_reasons_reach_the_log_of_the_parent(workers, roll_folder, caplog):
    """子プロセスで起きた解析の失敗の理由が、親のログに1回だけ残る"""
    with caplog.at_level(logging.INFO):
        list(workers.analyze(list_images(roll_folder)))
    assert f"解析を始める 5枚 {roll_folder}" in caplog.text
    failed = [r for r in caplog.records if "解析に失敗" in r.getMessage()]
    assert len(failed) == 1 and failed[0].name == "filmscan135.imaging.pipeline"
    assert "IMG_11.png 解析に失敗: 送り穴の候補が足りない" in failed[0].getMessage()


def test_unexpected_error_does_not_stop_the_others(workers, roll_folder, tmp_path, caplog):
    jobs, r = _jobs(workers, roll_folder, tmp_path / "out")
    jobs[1] = replace(jobs[1], tone=None)  # 子プロセスの中で AttributeError になる
    got = {x.frame_id: x for x in workers.export(jobs, r)}
    assert [got[f"IMG_{i}.png"].status for i in (1, 2, 3)] == [ExportStatus.SAVED, ExportStatus.FAILED, ExportStatus.SAVED]
    assert got["IMG_2.png"].error == "処理できませんでした" and "AttributeError" in got["IMG_2.png"].detail
    assert caplog.text.count("IMG_2.png 書き出しに失敗") == 1 and "Traceback" in caplog.text  # 起きた場所も残る


def test_cancel(workers, roll_folder, tmp_path):
    photos = list_images(roll_folder)
    cancel = Event()
    cancel.set()
    assert list(workers.analyze(photos * 5, cancel)) == []
    jobs, r = _jobs(workers, roll_folder, tmp_path / "out")  # 中止した後も、続けて使える
    assert len(jobs) == 3
    cancel, results = Event(), []
    for x in workers.export(jobs * 6, r, cancel):
        results.append(x)
        cancel.set()
    count = [x.status for x in results]
    assert len(count) == 18 and count.count(ExportStatus.CANCELLED) >= 12
    saved = {x.path.name for x in results if x.status is ExportStatus.SAVED}
    assert saved == {p.name for p in (tmp_path / "out").iterdir()}  # 中止したファイルや、書きかけは残らない


def test_nothing_starts_after_the_cancel(tmp_path, monkeypatch):
    """中止の後で子プロセスに届いたコマは、読み込みも描画もしない"""
    stop = Event()
    stop.set()
    monkeypatch.setattr(batch, "_stop", stop)
    for name in ("render_export", "render_quad", "destination"):
        monkeypatch.setattr(batch, name, lambda *_: pytest.fail("始めてしまった"))
    monkeypatch.setattr(batch.pipeline, "analyze", lambda *_: pytest.fail("始めてしまった"))
    f = frame("a.png", Confidence.HIGH)
    job = plan_export(tmp_path, [Path("a.png")], [f], RollSettings(), include_unreviewed=False).jobs[0]
    assert batch._export((job, RollSettings())) is None and batch._analyze(Path("a.png")) is None


def test_abandoned_loop(workers, roll_folder):
    """途中で受け取るのをやめても、次の処理に影響しない"""
    photos = list_images(roll_folder)
    for _ in workers.analyze(photos):
        break
    assert len(list(workers.analyze(photos))) == len(photos)


def test_abandoned_export_writes_no_more(workers, roll_folder, tmp_path):
    jobs, r = _jobs(workers, roll_folder, tmp_path / "out")
    for _ in workers.export(jobs * 6, r):
        break
    list(workers.analyze(list_images(roll_folder)))  # 残っていれば、これより先に書き出される
    assert len(list((tmp_path / "out").iterdir())) <= 1 + 2 * workers.n


def _signal(_):
    return signal.getsignal(signal.SIGINT) == signal.SIG_IGN


def test_workers_ignore_ctrl_c(workers):
    """Ctrl+C は親だけが受ける。子が受けると、書きかけのファイルを片付けずに終わる"""
    assert [x for _, x in workers._run(_signal, [1, 2], None)] == [True, True]


def _die(_):
    import os
    os._exit(3)


def test_dead_worker():
    with Workers(1) as w, pytest.raises(WorkerError):
        list(w._run(_die, [1, 2], None))


# ---------------------------------------------------------------- CLI


def test_children_follow_the_parent():
    """アプリが強制終了されても、子プロセスが残らない"""
    code = ("import os\n"
            "from filmscan135.app.batch import Workers\n"
            "w = Workers(2)\n"
            "w._pool.submit(os.getpid).result()\n"
            "print(*w._pool._processes, flush=True)\n"
            "os._exit(1)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    children = [int(x) for x in done.stdout.split()]
    end = time.monotonic() + 15
    while any(map(strips._is_running, children)):
        assert time.monotonic() < end
        time.sleep(0.1)
    assert children


def test_cli(roll_folder, tmp_path, capsys):
    before = {p.name: p.read_bytes() for p in roll_folder.iterdir()}
    out = tmp_path / "出力"
    args = [str(roll_folder), "--out", str(out), "--jobs", "2"]
    assert cli.main(args) == 1  # 枠を決められない写真がある
    text = capsys.readouterr().out
    assert sorted(p.name for p in out.iterdir()) == [f"IMG_{i}_positive.jpg" for i in (1, 2, 3)]
    assert "要確認のコマは除きました" in text and "IMG_10.png" in text
    assert "枠を決められず、書き出せなかったコマ 1コマ  IMG_11.png" in text
    assert cli.main([*args, "--include-unreviewed", "--format", "tiff", "--perforation", "--mirror"]) == 1
    assert "確かめていない要確認のコマを含みます: 1コマ" in capsys.readouterr().out
    assert sorted(p.name for p in out.glob("*.tif")) == [f"IMG_{i}_positive.tif" for i in (10, 1, 2, 3)]
    with Image.open(out / "IMG_1_positive.tif") as wide, Image.open(out / "IMG_1_positive.jpg") as plain:
        assert wide.height == pytest.approx(34.47 * 40, abs=6) and wide.width == plain.width
        a, b = np.asarray(wide) / 65535, np.asarray(plain) / 255
    mid = a[a.shape[0] // 2 - 100:a.shape[0] // 2 + 100, ::-1]  # 裏返し
    rows = [np.abs(0.9 * b[i:i + 200] + 0.1 - mid).mean() for i in range(b.shape[0] // 2 - 110, b.shape[0] // 2 - 90)]
    assert min(rows) < 0.02
    assert {p.name: p.read_bytes() for p in roll_folder.iterdir()} == before  # 元の写真は変えない


def test_cli_exit_code(roll_folder, tmp_path, capsys):
    """失敗したコマがあれば1、すべて書き出せれば0"""
    folder, out = tmp_path / "写真", tmp_path / "out"
    folder.mkdir()
    for p in list_images(roll_folder)[:3]:
        shutil.copy(p, folder)
    args = [str(folder), "--out", str(out), "--jobs", "3", "--on-conflict", "overwrite"]
    (out / "IMG_2_positive.jpg").mkdir(parents=True)  # 同じ名前のフォルダがあり、書けない
    assert cli.main(args) == 1
    text = capsys.readouterr().out
    assert "書き出し 2コマ" in text and "失敗 IMG_2.png: 書き出し先に保存できませんでした" in text
    assert "画面で決めた設定" not in text
    (out / "IMG_2_positive.jpg").rmdir()
    (folder / "filmscan135.json").write_text("{", "utf8")  # 画面で決めた設定は使わない。黙って無視もしない
    assert cli.main(args) == 0
    assert "画面で決めた設定" in capsys.readouterr().out
    assert (folder / "filmscan135.json").read_text("utf8") == "{"


def test_cli_log(roll_folder, tmp_path, local_data, capfd):
    """画面と同じログに、コマごとの判定と、失敗の理由を残す。終わったらファイルを放す"""
    before = list(logging.getLogger().handlers)
    assert cli.main([str(roll_folder), "--out", str(tmp_path / "out"), "--jobs", "2"]) == 1
    text = (local_data / "logs" / "filmscan135.log").read_text("utf-8")
    assert "IMG_1.png 孔" in text and "IMG_11.png 解析に失敗: 送り穴の候補が足りない" in text and "書き出しを始める 3コマ" in text
    found = [line.split(" LatticeInfo(")[0].split()[-1] for line in text.splitlines() if " LatticeInfo(" in line]
    assert sorted(found) == [f"IMG_{i}.png" for i in (1, 10, 2, 3)]  # 子プロセスの INFO の記録も、1回ずつ残る
    assert logging.getLogger().handlers == before and capfd.readouterr().err == ""


def test_cli_continues_after_a_failed_decision(roll_folder, tmp_path, capsys, monkeypatch):
    real = roll_session.decide

    def decide(a, *rest):
        if a.frame_id == "IMG_2.png":
            raise MemoryError
        return real(a, *rest)

    monkeypatch.setattr(roll_session, "decide", decide)
    assert cli.main([str(roll_folder), "--out", str(tmp_path / "out"), "--jobs", "2"]) == 1
    text = capsys.readouterr().out
    assert "IMG_2.png  失敗  処理できませんでした" in text and "書き出し 2コマ" in text
    assert "枠を決められず、書き出せなかったコマ 2コマ  IMG_2.png, IMG_11.png" in text


def test_cli_contact_sheet(roll_folder, tmp_path, capsys):
    out, name = tmp_path / "out", f"{roll_folder.name}_コンタクトシート.jpg"
    args = [str(roll_folder), "--out", str(out), "--jobs", "3", "--contact-sheet", "--on-conflict", "overwrite"]
    assert cli.main(args) == 1  # 枠を決められない写真があるので1
    assert f"コンタクトシート {name}\n" in capsys.readouterr().out
    assert sorted(p.name for p in out.iterdir()) == [f"IMG_{i}_positive.jpg" for i in (1, 2, 3)] + [name]
    (out / name).unlink()
    (out / name).mkdir()
    assert cli.main(args) == 1
    assert "コンタクトシートを作れませんでした: 書き出し先に保存できませんでした" in capsys.readouterr().out


def test_cli_with_many_frames(roll_folder, tmp_path, monkeypatch, local_data):
    """コマが多いと、帯を一時フォルダに置く。結果は同じで、終わったら消える"""
    plain, filed = tmp_path / "a", tmp_path / "b"
    assert cli.main([str(roll_folder), "--out", str(plain), "--jobs", "2"]) == 1
    seen = []
    real = cli._report
    monkeypatch.setattr(strips, "IN_MEMORY", 4)
    monkeypatch.setattr(cli, "_report", lambda frames, roll, *_: (
        seen.extend((local_data / "cache").rglob("*.npy")), real(frames, roll),
        seen.append(all(f.analysis.strip is None for f in frames))))
    assert cli.main([str(roll_folder), "--out", str(filed), "--jobs", "2"]) == 1
    assert len(seen) == 5 and seen[-1] and list((local_data / "cache").iterdir()) == []
    assert {p.name: p.read_bytes() for p in plain.iterdir()} == {p.name: p.read_bytes() for p in filed.iterdir()}


@pytest.mark.parametrize("roll, text", [
    (RollValues(1.0, 36.9, 1.6, 26.45, 8), None),
    (RollValues(1.0, 36.9, 1.6, 26.45, 8, mixed=("b.png", "c.png")), "別のフィルムが混ざっている可能性があります: b.png, c.png\n"),
    (RollValues(None, 36.9, 1.6, 26.45, 8), "別のフィルムが混ざっている可能性があります\n"),
    (RollValues(None, 36.9, 1.6, 26.45, 2), "ロールの基準を求められませんでした"),
])
def test_cli_warnings_about_the_roll(capsys, roll, text):
    cli._report([frame("a.png", Confidence.HIGH)], roll)
    out = capsys.readouterr().out
    assert text in out if text else "可能性" not in out and "ロールの基準" not in out


def test_ctrl_c(roll_folder, tmp_path, capsys, monkeypatch):
    before = signal.getsignal(signal.SIGINT)
    monkeypatch.setattr(cli, "_report", lambda *_: signal.raise_signal(signal.SIGINT))  # 判定の直後に押された
    assert cli.main([str(roll_folder), "--out", str(tmp_path / "out"), "--jobs", "2"]) == 1
    assert "中止しました。残り 3コマは書き出していません" in capsys.readouterr().out
    assert not list(tmp_path.rglob("*.jpg")) + list(tmp_path.rglob("*.part"))
    assert signal.getsignal(signal.SIGINT) is before


@pytest.mark.parametrize("args", [["ない"], ["."], ["写真", "--out", "写真"], ["写真", "--quality", "0"], ["写真", "--jobs", "0"]])
def test_cli_wrong_arguments(tmp_path, monkeypatch, args):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "写真").mkdir()
    (tmp_path / "写真" / "a.jpg").touch()
    with pytest.raises(SystemExit) as ex:
        cli.main(args)
    assert ex.value.code == 2


def test_cli_does_not_import_gui():
    import subprocess
    import sys
    code = "import sys, filmscan135.cli; sys.exit(any(m.startswith('PySide6') for m in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
