"""テストは多くのプロセスで並行して走るので、1つのプロセスの中では計算のスレッドを増やさない。"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # numpy を読み込む前に決める。子プロセスにも引き継がれる

import importlib.util  # noqa: E402

import cv2  # noqa: E402

cv2.setNumThreads(1)

import pytest  # noqa: E402
from samples import REFERENCE  # noqa: E402


@pytest.fixture(scope="session")
def reference():
    """参照実装のモジュール"""
    spec = importlib.util.spec_from_file_location("reference", REFERENCE / "参照実装.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def local_data(tmp_path_factory, monkeypatch):
    """アプリのデータの置き場所。本物の %LOCALAPPDATA% には触らない"""
    folder = tmp_path_factory.mktemp("local")
    monkeypatch.setenv("LOCALAPPDATA", str(folder))
    return folder / "filmscan135"
