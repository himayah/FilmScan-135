"""検出用の帯の一時保存(設計書4.3)"""

import os
import subprocess
import sys

import film
import numpy as np
import pytest
from film import Film

from filmscan135.app import strips
from filmscan135.app.strips import StripStore, clean_cache

pytestmark = pytest.mark.usefixtures("local_data")


def test_small_roll_stays_in_memory(local_data):
    s, a = StripStore(50), film.analysis(Film())
    assert s.put(a) is a and s.load(a) is a
    s.close()
    assert not local_data.exists()


def test_large_roll_goes_to_files(local_data):
    first, second = StripStore(51), StripStore(51)
    folders = sorted((local_data / "cache").iterdir())
    assert len(folders) == 2 and all(p.name.startswith(f"{os.getpid()}_") for p in folders)
    a = film.analysis(Film(), "写真 1.HEIC")
    b = first.put(a)
    assert b.strip is None and b.map is a.map
    c = first.load(b)
    assert c.strip.dtype == np.float16 and np.array_equal(c.strip, a.strip)
    bad = film.failed("b.png")
    assert first.put(bad) is bad and first.load(bad) is bad
    first.close()
    assert first.closed and len(list((local_data / "cache").iterdir())) == 1
    with pytest.raises(OSError):
        first.load(b)
    second.close()


def test_disk_errors_keep_the_strip_in_memory(local_data, monkeypatch, caplog):
    s, a = StripStore(51), film.analysis(Film())

    def full(path, *_, **__):
        path.write_bytes(b"half")
        raise OSError("容量不足")

    monkeypatch.setattr(strips.np, "save", full)
    assert s.put(a) is a and s.load(a) is a and "容量不足" in caplog.text
    assert not list((local_data / "cache").rglob("*.npy"))
    s.close()
    (local_data / "cache").rmdir()
    (local_data / "cache").write_text("フォルダを作れない", "utf-8")
    assert StripStore(51).put(a) is a


def test_clean_cache(local_data):
    clean_cache()  # フォルダがなくても止まらない
    dead = subprocess.Popen([sys.executable, "-c", ""])
    dead.wait()  # dead を持っている間は、番号は使い回されない
    root = local_data / "cache"
    for name in (f"{dead.pid}_1", f"{os.getpid()}_1", "メモ", "99999999999999_1"):
        (root / name).mkdir(parents=True)
        (root / name / "a.npy").touch()
    clean_cache()
    assert {p.name for p in root.iterdir()} == {f"{os.getpid()}_1", "メモ"}
