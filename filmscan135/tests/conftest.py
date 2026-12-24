"""テストは多くのプロセスで並行して走るので、1つのプロセスの中では計算のスレッドを増やさない。"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # numpy を読み込む前に決める。子プロセスにも引き継がれる

import cv2  # noqa: E402

cv2.setNumThreads(1)
