"""ログのファイル(設計書9章)"""

import logging
import sys

import pytest

from filmscan135.app import logs


@pytest.fixture
def small(local_data, monkeypatch):
    monkeypatch.setattr(logs, "MAX_BYTES", 1000)
    opened = []

    def start():
        opened.append(logs.start_log())
        logging.getLogger().removeHandler(opened[-1])  # ほかのテストの記録を混ぜない
        return opened[-1]

    yield start, local_data / "logs"
    for h in opened:
        h.close()


def write(handler, numbers):
    for i in numbers:
        handler.handle(logging.LogRecord("試し", logging.INFO, "", 0, "%03d番", (i,), None))


def lines(folder):
    return sorted(x for p in folder.iterdir() for x in p.read_text("utf-8").splitlines())


@pytest.mark.skipif(sys.platform != "darwin", reason="Mac では、開いているファイルの名前も変えられる")
def test_nothing_is_lost_while_another_app_is_open_on_mac(small, capsys, monkeypatch):
    """片方が入れ替えても、もう片方は、名前の変わったファイルに書き続ける。上限を超えると、自分も入れ替える"""
    monkeypatch.setattr(logs, "FILES", 50)
    start, folder = small
    first, second = start(), start()
    for i in range(0, 80, 2):
        write(first, [i])
        write(second, [i + 1])
    assert capsys.readouterr().err == "" and len(list(folder.iterdir())) > 1
    assert sorted(int(x[-4:-1]) for x in lines(folder)) == list(range(80))


@pytest.mark.skipif(sys.platform == "darwin", reason="Windows では、開いているファイルの名前を変えられない")
def test_nothing_is_lost_while_another_app_is_open(small, capsys):
    """2つ起動していると、ファイルの名前を変えられない。上限を超えても書き足し、片方を閉じたら入れ替える"""
    start, folder = small
    first, second = start(), start()
    write(first, range(40))
    write(second, range(40, 80))
    assert [p.name for p in folder.iterdir()] == ["filmscan135.log"] and capsys.readouterr().err == ""
    second.close()
    write(first, range(80, 82))
    assert sorted(p.name for p in folder.iterdir()) == ["filmscan135.log", "filmscan135.log.1"]
    assert [int(x[-4:-1]) for x in sorted(lines(folder), key=lambda x: x[-4:])] == list(range(82))


def test_old_files_are_removed(small):
    start, folder = small
    write(start(), range(200))
    assert len(list(folder.iterdir())) == 1 + logs.FILES and "199番" in (folder / "filmscan135.log").read_text("utf-8")


def test_app_works_without_a_log(local_data):
    local_data.write_text("フォルダを作れない", "utf-8")
    before = list(logging.getLogger().handlers)
    assert logs.start_log() is None
    with logs.logging_to_file():
        pass
    assert logging.getLogger().handlers == before
