# -*- coding: utf-8 -*-
"""filmscan135 GUIモック。検出結果は事前計算したもの。元画像の解析と書き出しは行わない。"""
import copy, ctypes, json, sys
from collections import OrderedDict
from pathlib import Path


def fatal(text):   # コンソールなしで起動するので、失敗は必ず画面に出す
    ctypes.windll.user32.MessageBoxW(None, text, "filmscan135(画面モック)を起動できません", 0x10)


try:
    import cv2, numpy as np
    from PySide6.QtCore import *
    from PySide6.QtGui import *
    from PySide6.QtWidgets import *
except ImportError as ex:
    if __name__ == "__main__": fatal(f"必要なライブラリを読み込めませんでした。\n{ex}")
    raise

HERE = Path(__file__).resolve().parent; DATA = HERE / "data"; D = 28.17; EDGE = 3.15; UI = (DATA / "ui").as_posix()
C = dict(bg="#1c1c1c", panel="#262626", raised="#333333", line="#3d3d3d", text="#e6e6e6", sub="#a3a3a3", sel="#3a4a5c", focus="#7fb0e0",
         review="#f0a53a", est="#d9cf7a", ok="#7cc7a0", manual="#8fbdf0", off="#777777")
STATUS = {  # 表示名, 色, 記号
    "review": ("要確認", C["review"], "!"), "est": ("一部推定", C["est"], "~"), "auto": ("自動", C["sub"], ""),
    "manual": ("手動調整", C["manual"], "✎"), "done": ("確認済み", C["ok"], "✓"), "off": ("書き出さない", C["off"], "×")}
FOLDERS = {"Samples": "Samples(直下)", "fs001": "fs001", "fs002": "fs002", "fs003": "fs003"}
QSS = f"""
* {{ font-family:'Yu Gothic UI','Meiryo UI'; font-size:13px; color:{C['text']}; }}
QMainWindow,QDialog,QWidget#root {{ background:{C['bg']}; }}
QMenuBar,QMenu,QStatusBar {{ background:{C['panel']}; }} QMenuBar::item:selected,QMenu::item:selected {{ background:{C['sel']}; }}
QWidget#bar,QWidget#side,QWidget#left {{ background:{C['panel']}; }}
QPushButton {{ background:{C['raised']}; border:1px solid {C['line']}; border-radius:4px; padding:6px 12px; }}
QPushButton:hover {{ background:#404040; }} QPushButton:pressed {{ background:#2b2b2b; }} QPushButton:disabled {{ color:#777; }}
QPushButton:focus,QComboBox:focus,QSlider:focus,QListWidget:focus {{ border:1px solid {C['focus']}; }}
QPushButton#primary {{ background:#d8d8d8; color:#161616; border:none; font-weight:600; }} QPushButton#primary:hover {{ background:#f2f2f2; }}
QPushButton#primary:disabled {{ background:{C['raised']}; color:#777; }}
QPushButton#tab {{ border:none; border-radius:0; background:transparent; padding:10px 16px; color:{C['sub']}; }}
QPushButton#tab:checked {{ color:{C['text']}; border-bottom:2px solid {C['text']}; font-weight:600; }}
QComboBox {{ background:{C['raised']}; border:1px solid {C['line']}; border-radius:4px; padding:5px 8px; }}
QComboBox::drop-down {{ border:0; width:22px; }}
QComboBox::down-arrow {{ image:url({UI}/down.svg); width:16px; height:16px; }}
QComboBox QAbstractItemView {{ background:{C['raised']}; selection-background-color:{C['sel']}; }}
QListWidget {{ background:{C['bg']}; border:1px solid transparent; outline:0; }}
QLabel#h {{ font-weight:600; font-size:14px; }} QLabel#sub {{ color:{C['sub']}; }} QLabel#name {{ font-size:17px; font-weight:600; }}
QSplitter::handle {{ background:{C['line']}; }} QSplitter::handle:horizontal {{ width:1px; }} QSplitter::handle:vertical {{ height:1px; }}
QSlider::groove:horizontal {{ height:3px; background:#555; border-radius:1px; }} QSlider::handle:horizontal {{ width:14px; height:14px; margin:-6px 0; border-radius:7px; background:#d0d0d0; }}
QCheckBox {{ spacing:7px; }} QCheckBox::indicator {{ width:16px; height:16px; image:url({UI}/off.svg); }} QCheckBox::indicator:checked {{ image:url({UI}/on.svg); }}
QScrollBar:vertical {{ background:transparent; width:10px; }} QScrollBar::handle:vertical {{ background:#555; border-radius:5px; min-height:30px; }} QScrollBar::add-line,QScrollBar::sub-line {{ height:0; }}
QToolTip {{ background:#111; color:{C['text']}; border:1px solid {C['line']}; }}
"""


PF_TIP = "このフォルダの全コマを、送り穴のある縁まで含めて切り出します。\nオフにすると、画像の部分だけを切り出します。"
def imread(p, flag): return cv2.imdecode(np.fromfile(str(p), np.uint8), flag)
def to_qimage(a):
    a = np.ascontiguousarray(a)
    if a.ndim == 2: return QImage(a.data, a.shape[1], a.shape[0], a.strides[0], QImage.Format_Grayscale8).copy()
    return QImage(a.data, a.shape[1], a.shape[0], a.strides[0], QImage.Format_BGR888).copy()


class Session:
    """コマの状態。実アプリの RollSession にあたる"""
    def __init__(s):
        d = json.loads((DATA / "frames.json").read_text("utf8")); s.k = d["k"]; s.all = d["frames"]; s.mirror = {}; s.perf = {}; s.cache = OrderedDict(); s.undo, s.redo = [], []
        s.st = {f["name"]: dict(turns=0, cand=None, off=dict(L=0., R=0., T=0., B=0.), ok=False, skip=False, gamma=None, black=0., white=0.) for f in s.all}
        s.by = {f["name"]: f for f in s.all}
    def frames(s, roll): return [f for f in s.all if f["roll"] == roll]
    def push(s, names): s.undo.append({n: copy.deepcopy(s.st[n]) for n in names}); s.redo.clear()
    def step(s, a, b):
        if not a: return []
        x = a.pop(); b.append({n: copy.deepcopy(s.st[n]) for n in x}); s.st.update(x); return list(x)
    def base(s, n): f, c = s.by[n], s.st[n]["cand"]; return f["auto"] if c is None else f["cands"][c]
    def edges(s, n):
        e = copy.deepcopy(s.base(n)["edges"])
        for k, v in s.st[n]["off"].items():
            if v: e[k]["pos"] += v; e[k]["src"] = "手動"
        return e
    def moved(s, n): t = s.st[n]; return t["cand"] is not None or any(t["off"].values())
    def status(s, n):
        t, c = s.st[n], s.by[n]["auto"]["conf"]
        if t["skip"]: return "off"
        if t["ok"]: return "done"
        if c == "REVIEW": return "review"
        if s.moved(n): return "manual"
        return "est" if c == "ESTIMATED" else "auto"
    def dens(s, n):
        return s.image("dens", n)
    def image(s, kind, n):
        k = (kind, n)
        if k not in s.cache: s.cache[k] = imread(DATA / kind / f"{n}.jpg", 0)
        s.cache.move_to_end(k)
        while len(s.cache) > 60: s.cache.popitem(False)
        return s.cache[k]
    def render(s, n, long_side):
        f, t, e = s.by[n], s.st[n], s.edges(n); W, H = e["R"]["pos"] - e["L"]["pos"] - .2, e["B"]["pos"] - e["T"]["pos"] - .2
        perf = s.perf.get(f["roll"]); H = D + 2 * EDGE if perf else H
        nx = int(long_side); ny = max(int(nx * H / W), 8); a, b = np.meshgrid((np.arange(nx) + .5) / nx, (np.arange(ny) + .5) / ny)
        q = lambda c, x: c["pos"] + c["tilt"] * x + c["bow"] * (1 - x * x); tp, bt = (-EDGE, D + EDGE) if perf else (q(e["T"], 2 * a - 1) + .1, q(e["B"], 2 * a - 1) - .1)
        V = tp + (bt - tp) * b; t_ = np.clip((2 * V - e["T"]["pos"] - e["B"]["pos"]) / (e["B"]["pos"] - e["T"]["pos"]), -1, 1) if perf else 2 * b - 1; l, r = q(e["L"], t_) + .1, q(e["R"], t_) - .1
        x, y = ((l + (r - l) * a - f["u0"]) * s.k - .5).astype(np.float32), ((V + 4.5) * s.k - .5).astype(np.float32); src = s.dens(n)
        z = max(W * s.k / nx, 1)
        if z > 1.5: src = cv2.blur(src, (int(z) | 1, int(z) | 1))
        d = cv2.remap(src, x, y, cv2.INTER_LINEAR).astype(np.float32) / 255 * (f["dhi"] - f["dlo"]) + f["dlo"]
        j0, j1 = [int((e[k]["pos"] + o + EDGE) / H * ny) for k, o in (("T", .7), ("B", -.7))] if perf else (int(.03 * ny), int(.97 * ny))
        c = d[j0:j1, int(.03 * nx):int(.97 * nx)]; lo, hi = np.percentile(c, [.5, 99.7]); hi = max(hi, lo + .3); rg = hi - lo; lo, hi = lo + t["black"] * rg, hi - t["white"] * rg
        v = np.clip((d - lo) / max(hi - lo, .02), 0, 1); mv = v[j0:j1] if perf else v; g = t["gamma"] or float(np.clip(np.log(np.clip(np.median(mv), .02, .98)) / np.log(.35), 1, 1.6)); v = v ** (1 / g)
        if perf:   # 未露光の縁を真っ黒にせず、送り穴(さらに濃い黒)と見分けられるようにする
            x2 = s.image("edge", n); x2 = cv2.blur(x2, (int(z) | 1, int(z) | 1)) if z > 1.5 else x2; sd = cv2.remap(x2, x, y, cv2.INTER_LINEAR).astype(np.float32) / 255 - .5; toe = np.clip((sd + .15) / .15, 0, 1); v = .10 * toe + .90 * v
        v = (v * 255 + .5).astype(np.uint8)
        if s.mirror.get(f["roll"]): v = v[:, ::-1]
        return np.ascontiguousarray(np.rot90(v, t["turns"])), g


class Delegate(QStyledItemDelegate):
    """一覧(1列)と全コマ表示(格子)の両方を描く"""
    def __init__(s, win, grid): super().__init__(win); s.w, s.grid = win, grid
    def sizeHint(s, o, i): return QSize(s.w.cell, int(s.w.cell * .86)) if s.grid else QSize(200, 74)
    def paint(s, p, o, i):
        n = i.data(Qt.UserRole); r = o.rect.adjusted(3, 2, -3, -2); p.save(); p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform); sel = o.state & QStyle.State_Selected
        p.setPen(QPen(QColor(C["focus"]), 1.5) if sel else Qt.NoPen); p.setBrush(QColor(C["sel"]) if sel else QColor(C["panel"] if s.grid else "transparent")); p.drawRoundedRect(QRectF(r), 4, 4)
        st = s.w.s.status(n); label, col, mk = STATUS[st]; box = QRect(r.x() + 8, r.y() + 8, r.width() - 16, r.height() - 38) if s.grid else QRect(r.x() + 6, r.y() + 5, 88, 60)
        px = s.w.thumb(n); q = px.size().scaled(box.size(), Qt.KeepAspectRatio); t = QRect(QPoint(0, 0), q); t.moveCenter(box.center()); p.setOpacity(.35 if st == "off" else 1); p.drawPixmap(t, px); p.setOpacity(1)
        f = QFont(o.font); f.setBold(True); txt = f"{mk} {label}" if mk else label
        if s.grid:
            y = QRect(box.x(), r.bottom() - 27, box.width(), 22); p.setFont(f); p.setPen(QColor(C["text"])); p.drawText(y, Qt.AlignVCenter, n[4:]); p.setFont(o.font); p.setPen(QColor(col)); p.drawText(y, Qt.AlignVCenter | Qt.AlignRight, "" if st == "auto" else txt)
        else:
            x = r.x() + 104; p.setFont(f); p.setPen(QColor(C["text"])); p.drawText(x, r.y() + 28, n); p.setFont(o.font); p.setPen(QColor(col)); p.drawText(x, r.y() + 50, txt)
        p.restore()


class StripView(QGraphicsView):
    """まっすぐにしたネガ。シーン座標はフィルム座標(mm)"""
    picked, dragged, released = Signal(int), Signal(str, float), Signal()
    def __init__(s, win):
        super().__init__(); s.w = win; s.setScene(QGraphicsScene(s)); s.item = s.scene().addPixmap(QPixmap()); s.item.setTransformationMode(Qt.SmoothTransformation); s.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        s.setFrameShape(QFrame.NoFrame); s.setBackgroundBrush(QColor("#121212")); s.setMouseTracking(True); s.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); s.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        s.n = None; s.hover = None; s.drag = None; s.setMinimumHeight(180); s.setFocusPolicy(Qt.NoFocus); s.setViewportUpdateMode(QGraphicsView.FullViewportUpdate); s.grab_u = None
    def show_frame(s, n):
        if n != s.n:
            s.n, s.hover, s.drag = n, None, None; f = s.w.s.by[n]; k = s.w.s.k; s.item.setPixmap(QPixmap.fromImage(to_qimage(imread(DATA / "neg" / f"{n}.jpg", 1)))); s.item.setScale(1 / k); s.item.setPos(f["u0"], -4.5); s.scene().setSceneRect(s.item.sceneBoundingRect())
        s.fit(); s.viewport().update()
    def fit(s):
        if not s.n: return
        s.resetTransform(); r = s.sceneRect(); a = min((s.viewport().width() - 16) / r.width(), (s.viewport().height() - 16) / r.height()); fl = -1 if s.w.s.st[s.n]["turns"] == 2 else 1; s.scale(a * s.w.xsign(), a * fl); s.centerOn(r.center())
    def resizeEvent(s, e): super().resizeEvent(e); s.fit()
    @staticmethod
    def curves(e):
        t = np.linspace(-1, 1, 25); q = lambda c: c["pos"] + c["tilt"] * t + c["bow"] * (1 - t * t); L, R, T, B = [e[k]["pos"] for k in "LRTB"]; v, u = (T + B) / 2 + t * (B - T) / 2, (L + R) / 2 + t * (R - L) / 2
        return {k: QPolygonF([QPointF(a, b) for a, b in zip(x, y)]) for k, x, y in (("L", q(e["L"]), v), ("R", q(e["R"]), v), ("T", u, q(e["T"])), ("B", u, q(e["B"])))}
    @staticmethod
    def cut_curves(e):   # 送り穴まで含めるときに実際に切り出す範囲
        v = np.linspace(-EDGE, D + EDGE, 49); t = np.clip((2 * v - e["T"]["pos"] - e["B"]["pos"]) / (e["B"]["pos"] - e["T"]["pos"]), -1, 1); q = lambda c: c["pos"] + c["tilt"] * t + c["bow"] * (1 - t * t); l, r = [QPolygonF([QPointF(a, b) for a, b in zip(q(e[k]), v)]) for k in "LR"]
        return dict(L=l, R=r, T=QPolygonF([l[0], r[0]]), B=QPolygonF([l[len(l) - 1], r[len(r) - 1]]))
    @staticmethod
    def outline(c): return QPolygonF(list(c["T"]) + list(c["R"]) + list(c["B"])[::-1] + list(c["L"])[::-1])
    def drawForeground(s, p, rect):
        if not s.n: return
        e = s.w.s.edges(s.n); c = s.curves(e); o = QPainterPath(); o.addRect(s.sceneRect()); i = QPainterPath(); cut = s.outline(s.cut_curves(e)) if s.w.s.perf.get(s.w.roll) else s.outline(c); i.addPolygon(cut); i.closeSubpath(); p.fillPath(o.subtracted(i), QColor(0, 0, 0, 120)); p.setBrush(Qt.NoBrush)
        if s.w.s.perf.get(s.w.roll): pen = QPen(QColor(C["text"]), 1.6); pen.setCosmetic(True); p.setPen(pen); p.drawPolygon(cut)
        if s.hover is not None: pen = QPen(QColor("#ffffff"), 1.5, Qt.DashLine); pen.setCosmetic(True); p.setPen(pen); p.drawPolygon(s.outline(s.curves(s.w.s.by[s.n]["cands"][s.hover]["edges"])))
        for k, l in c.items():
            src = e[k]["src"]; col, sty = (C["manual"], Qt.SolidLine) if src == "手動" else (C["ok"], Qt.SolidLine) if src == "測定" else (C["review"], Qt.DashLine)
            pen = QPen(QColor(0, 0, 0, 170), 5); pen.setCosmetic(True); p.setPen(pen); p.drawPolyline(l); pen = QPen(QColor(col), 3.5 if s.drag == k else 2.2, sty); pen.setCosmetic(True); p.setPen(pen); p.drawPolyline(l)
    def near_edge(s, pt):
        c = s.curves(s.w.s.edges(s.n)); best = (9, None)
        for k, l in c.items():
            for a in l: 
                d = s.mapFromScene(a) - pt; other = abs(d.y()) if k in "LR" else abs(d.x()); w = abs(d.x()) if k in "LR" else abs(d.y())
                if other < 25 and w < best[0]: best = (w, k)
        return best[1]
    def inside(s, q): return s.outline(s.curves(s.w.s.edges(s.n))).containsPoint(q, Qt.OddEvenFill)
    def nearest(s, u): return int(np.argmin([abs(c["c"] - u) for c in s.w.s.by[s.n]["cands"]]))
    def cand_at(s, q):   # クリックした所が枠に入る候補のうち、今の位置から最も近いもの
        cs = s.w.s.by[s.n]["cands"]; i = s.w.cand_now(); ok = [j for j, c in enumerate(cs) if c["edges"]["L"]["pos"] - .3 <= q.x() <= c["edges"]["R"]["pos"] + .3]
        return min(ok, key=lambda j: abs(j - i)) if ok else s.nearest(q.x())
    def mousePressEvent(s, e):
        if e.button() != Qt.LeftButton or not s.n: return
        s.drag = s.near_edge(e.position().toPoint())
        if s.drag: s.w.s.push([s.n]); s.viewport().update()
        else:
            q = s.mapToScene(e.position().toPoint())
            if s.inside(q): s.grab_u = q.x() - s.w.s.by[s.n]["cands"][s.w.cand_now()]["c"]; s.viewport().setCursor(Qt.ClosedHandCursor)
            else: s.hover = None; s.picked.emit(s.cand_at(q))
    def mouseMoveEvent(s, e):
        if not s.n: return
        pt = e.position().toPoint(); q = s.mapToScene(pt)
        if s.drag: s.dragged.emit(s.drag, q.x() if s.drag in "LR" else q.y()); return
        if s.grab_u is not None:
            i = s.nearest(q.x() - s.grab_u)
            if i != s.w.cand_now(): s.picked.emit(i)
            return
        k = s.near_edge(pt); s.viewport().setCursor(Qt.SizeHorCursor if k and k in "LR" else Qt.SizeVerCursor if k else Qt.OpenHandCursor)
        h = None if k or s.inside(q) else s.cand_at(q)
        if h is not None: s.viewport().setCursor(Qt.PointingHandCursor)
        if h != s.hover: s.hover = h; s.viewport().update()
    def mouseReleaseEvent(s, e):
        s.grab_u = None; s.viewport().setCursor(Qt.OpenHandCursor)
        if s.drag: s.drag = None; s.released.emit(); s.viewport().update()
    def leaveEvent(s, e): s.hover = None; s.viewport().update()


class ResultView(QWidget):
    def __init__(s): super().__init__(); s.px = QPixmap(); s.setMinimumSize(240, 180)
    def paintEvent(s, e):
        p = QPainter(s); p.fillRect(s.rect(), QColor("#121212")); p.setRenderHint(QPainter.SmoothPixmapTransform)
        if not s.px.isNull(): q = s.px.size().scaled(s.size() - QSize(16, 16), Qt.KeepAspectRatio); r = QRect(QPoint(0, 0), q); r.moveCenter(s.rect().center()); p.drawPixmap(r, s.px)


class FailedView(QWidget):
    """送り穴が見つからなかったコマ: 元画像に四隅を直接置く"""
    def __init__(s): super().__init__(); s.px = QPixmap(str(DATA / "failed.jpg")); s.q = [QPointF(.12, .06), QPointF(.86, .09), QPointF(.86, .71), QPointF(.12, .7)]; s.d = None; s.setMouseTracking(True)
    def area(s): q = s.px.size().scaled(s.size() - QSize(16, 16), Qt.KeepAspectRatio); r = QRect(QPoint(0, 0), q); r.moveCenter(s.rect().center()); return QRectF(r)
    def pts(s): r = s.area(); return [QPointF(r.x() + a.x() * r.width(), r.y() + a.y() * r.height()) for a in s.q]
    def paintEvent(s, e):
        p = QPainter(s); p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform); p.fillRect(s.rect(), QColor("#121212")); p.drawPixmap(s.area().toRect(), s.px); p.setPen(QPen(QColor(C["manual"]), 2.2)); p.drawPolygon(QPolygonF(s.pts())); p.setBrush(QColor(C["manual"]))
        for a in s.pts(): p.drawEllipse(a, 7, 7)
    def mousePressEvent(s, e): d = [(a - e.position()).manhattanLength() for a in s.pts()]; i = int(np.argmin(d)); s.d = i if d[i] < 30 else None
    def mouseMoveEvent(s, e):
        if s.d is not None: r = s.area(); q = e.position(); s.q[s.d] = QPointF(min(max((q.x() - r.x()) / r.width(), 0), 1), min(max((q.y() - r.y()) / r.height(), 0), 1)); s.update()
    def mouseReleaseEvent(s, e): s.d = None


def lab(t, name=None, wrap=False): l = QLabel(t); l.setObjectName(name or ""); l.setWordWrap(wrap); return l
def btn(t, f, name=None, tip=None):
    b = QPushButton(t); b.clicked.connect(lambda *_: f()); b.setObjectName(name or ""); b.setFocusPolicy(Qt.TabFocus)
    if tip: b.setToolTip(tip)
    return b
def row(*w, m=(0, 0, 0, 0), sp=6):
    h = QHBoxLayout(); h.setContentsMargins(*m); h.setSpacing(sp)
    for x in w: h.addStretch(1) if x is None else h.addLayout(x) if isinstance(x, QLayout) else h.addWidget(x)
    return h


class Main(QMainWindow):
    def __init__(s):
        super().__init__(); s.s = Session(); s.roll = "fs002"; s.cur = None; s.cell = 230; s.th = {}; s.busy = False; s.setWindowTitle("filmscan135(画面モック)"); s.resize(1600, 940); s.build(); s.menus(); s.load("fs002")

    # ---------- 組み立て ----------
    def build(s):
        root = QWidget(objectName="root"); s.setCentralWidget(root); v = QVBoxLayout(root); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)
        bar = QWidget(objectName="bar"); s.folder = QComboBox(); [s.folder.addItem(t, k) for k, t in FOLDERS.items()]; s.folder.setCurrentIndex(2); s.folder.setMinimumWidth(170); s.folder.setToolTip("実際のアプリでは「フォルダを開く」になります"); s.folder.currentIndexChanged.connect(lambda: s.load(s.folder.currentData()))
        s.tab1 = btn("全コマ", lambda: s.mode(0), "tab"); s.tab2 = btn("1コマずつ", lambda: s.mode(1), "tab"); g = QButtonGroup(s)
        for t in (s.tab1, s.tab2): t.setCheckable(True); g.addButton(t)
        s.count = lab("", "sub"); s.exp = btn("書き出す…", s.export, "primary"); bar.setLayout(row(lab("フィルム", "sub"), s.folder, 0 or lab("  "), s.tab1, s.tab2, None, s.count, s.exp, m=(12, 4, 12, 4), sp=8)); v.addWidget(bar)
        s.prog = QProgressBar(); s.prog.setFixedHeight(4); s.prog.setTextVisible(False); s.prog.setStyleSheet(f"QProgressBar{{border:0;background:{C['panel']}}}QProgressBar::chunk{{background:{C['focus']}}}"); s.prog.hide(); v.addWidget(s.prog)
        s.stack = QStackedWidget(); v.addWidget(s.stack, 1)
        # 全コマ
        a = QWidget(); av = QVBoxLayout(a); av.setContentsMargins(12, 10, 12, 0); s.sel = lab("", "sub"); s.mir1 = QCheckBox("裏返し(文字が鏡文字のとき)"); s.mir1.setMinimumWidth(215); s.mir1.toggled.connect(s.set_mirror); s.pf1 = QCheckBox("パーフォレーションまで含める"); s.pf1.setMinimumWidth(205); s.pf1.setToolTip(PF_TIP); s.pf1.toggled.connect(s.set_perf); z = QSlider(Qt.Horizontal); z.setRange(150, 380); z.setValue(s.cell); z.setFixedWidth(130); z.valueChanged.connect(s.set_cell)
        av.addLayout(row(btn("↺ 左へ90°", lambda: s.rotate(1), tip="Shift+R"), btn("↻ 右へ90°", lambda: s.rotate(3), tip="R"), btn("180°", lambda: s.rotate(2), tip="F"), s.sel, None, s.pf1, lab(" "), s.mir1, lab("   大きさ", "sub"), z))
        s.grid = s.listw(True); s.grid.itemDoubleClicked.connect(lambda i: s.open(i.data(Qt.UserRole))); s.grid.itemSelectionChanged.connect(s.sel_text); av.addWidget(s.grid, 1); s.stack.addWidget(a)
        # 1コマずつ
        b = QSplitter(); s.stack.addWidget(b); left = QWidget(objectName="left"); lv = QVBoxLayout(left); lv.setContentsMargins(8, 8, 0, 0); s.filt = QComboBox(); s.filt.currentIndexChanged.connect(lambda: s.refill()); lv.addWidget(s.filt); s.list = s.listw(False); s.list.currentItemChanged.connect(lambda i, _: i and s.show_frame(i.data(Qt.UserRole))); lv.addWidget(s.list, 1); b.addWidget(left)
        mid = QWidget(); mv = QVBoxLayout(mid); mv.setContentsMargins(0, 0, 0, 0); mv.setSpacing(0); s.split = QSplitter(Qt.Vertical); mv.addWidget(s.split, 1); s.strip = StripView(s); s.res = ResultView(); s.split.addWidget(s.pane("ネガ(傾きと反りを補正したもの)", s.strip, s.legend())); s.split.addWidget(s.pane("仕上がり", s.res)); s.split.setSizes([500, 500]); s.split.setChildrenCollapsible(False)
        s.fail = FailedView(); s.failp = s.pane("元の写真", s.fail); s.failp.hide(); mv.addWidget(s.failp, 1)
        act = QWidget(objectName="bar"); act.setMinimumHeight(94); s.name = lab("", "name"); s.badge = QLabel(); s.why = lab("", "sub", True); s.why.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred); s.prev = btn("◀ 前の位置", lambda: s.shift(-1), tip="← 送り穴1つ分ずらす"); s.next = btn("次の位置 ▶", lambda: s.shift(1), tip="→ 送り穴1つ分ずらす"); s.okb = btn("この枠で確定", s.approve, "primary", "Enter")
        tx = QVBoxLayout(); tx.setSpacing(1); tx.addLayout(row(s.name, s.badge, None, sp=10)); tx.addWidget(s.why, 1); s.why.setAlignment(Qt.AlignTop | Qt.AlignLeft); act.setLayout(row(tx, s.prev, s.next, s.okb, m=(14, 8, 14, 8))); act.layout().setStretch(0, 1); mv.addWidget(act); b.addWidget(mid)
        b.addWidget(s.side()); b.setSizes([250, 1080, 280]); b.setStretchFactor(0, 0); b.setStretchFactor(1, 1); b.setStretchFactor(2, 0); b.setChildrenCollapsible(False)
        s.strip.picked.connect(s.pick); s.strip.dragged.connect(s.drag); s.strip.released.connect(lambda: s.touch([s.cur])); s.statusBar().showMessage("画面モックです。元の写真の解析と、ファイルの書き出しは行いません。")

    def listw(s, grid):
        l = QListWidget(); l.setItemDelegate(Delegate(s, grid)); l.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel); l.verticalScrollBar().setSingleStep(24)
        if grid: l.setViewMode(QListView.IconMode); l.setResizeMode(QListView.Adjust); l.setMovement(QListView.Static); l.setSelectionMode(QAbstractItemView.ExtendedSelection); l.setSpacing(2)
        return l
    def pane(s, title, w, extra=None):
        p = QWidget(); v = QVBoxLayout(p); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0); v.addLayout(row(lab(title, "sub"), None, *([extra] if extra else []), m=(12, 5, 12, 5))); v.addWidget(w, 1); return p
    def legend(s): return lab(f"<span style='color:{C['ok']}'>━</span> 検出した辺　<span style='color:{C['review']}'>╍</span> 推定した辺　<span style='color:{C['manual']}'>━</span> 手で動かした辺", "sub")
    def side(s):
        w = QWidget(objectName="side"); v = QVBoxLayout(w); v.setContentsMargins(14, 12, 14, 12); v.setSpacing(7); w.setMinimumWidth(262); w.setMaximumWidth(320)
        v.addWidget(lab("向き", "h")); v.addLayout(row(btn("↺ 90°", lambda: s.rotate(1), tip="Shift+R"), btn("↻ 90°", lambda: s.rotate(3), tip="R"), btn("180°", lambda: s.rotate(2), tip="F"))); v.addWidget(btn("以降のコマも同じ向きにする", s.rot_rest)); v.addSpacing(12)
        v.addWidget(lab("明るさ", "h")); s.sl = {}
        for k, t, a, b in (("gamma", "中間の明るさ", 60, 240), ("black", "黒の締まり", -20, 40), ("white", "白の伸び", -20, 60)):
            x = QSlider(Qt.Horizontal); x.setRange(a, b); val = lab("", "sub"); x.sliderPressed.connect(lambda: s.cur and s.s.push([s.cur])); x.valueChanged.connect(lambda z, k=k: s.tone(k, z)); s.sl[k] = (x, val); v.addLayout(row(lab(t), None, val)); v.addWidget(x)
        v.addLayout(row(btn("自動に戻す", s.tone_reset), btn("全コマに適用", s.tone_all), sp=6)); v.addSpacing(12)
        v.addWidget(lab("このコマ", "h")); s.skip = QCheckBox("書き出さない"); s.skip.toggled.connect(s.set_skip); v.addWidget(s.skip); s.back = btn("枠を自動検出に戻す", s.reset_box); v.addWidget(s.back); v.addSpacing(12)
        v.addWidget(lab("フィルム全体(全コマ共通)", "h")); s.mir2 = QCheckBox("裏返し(文字が鏡文字のとき)"); s.mir2.toggled.connect(s.set_mirror); s.pf2 = QCheckBox("パーフォレーションまで含める"); s.pf2.setToolTip(PF_TIP); s.pf2.toggled.connect(s.set_perf); v.addWidget(s.pf2); v.addWidget(s.mir2); v.addStretch(1); s.info = lab("", "sub", True); v.addWidget(s.info)
        sc = QScrollArea(); sc.setWidget(w); sc.setWidgetResizable(True); sc.setFrameShape(QFrame.NoFrame); sc.setMinimumWidth(276); sc.setMaximumWidth(330); sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); return sc
    def menus(s):
        m = s.menuBar(); a = m.addMenu("ファイル"); a.addAction("フォルダを開く…", lambda: QMessageBox.information(s, "モック", "左上の「フィルム」で、4つのサンプルを切り替えられます。")); a.addAction("書き出す…", s.export); a.addSeparator(); a.addAction("終了", s.close)
        e = m.addMenu("編集"); e.addAction("元に戻す", QKeySequence("Ctrl+Z"), lambda: s.undo(0)); e.addAction("やり直す", QKeySequence("Ctrl+Y"), lambda: s.undo(1))
        t = m.addMenu("モック: 状態の例"); t.addAction("解析中の表示", s.demo_busy); s.fa = t.addAction("送り穴が見つからなかったコマの表示"); s.fa.setCheckable(True); s.fa.toggled.connect(s.demo_fail)
        for k, f in (("R", lambda: s.rotate(3)), ("Shift+R", lambda: s.rotate(1)), ("F", lambda: s.rotate(2))): QShortcut(QKeySequence(k), s, f)
        for w in (s.list,): w.installEventFilter(s)
        s.grid.installEventFilter(s)
    def eventFilter(s, o, e):
        if e.type() == QEvent.KeyPress:
            k = e.key()
            if o is s.list and k in (Qt.Key_Left, Qt.Key_Right): s.shift(-1 if k == Qt.Key_Left else 1); return True
            if k in (Qt.Key_Return, Qt.Key_Enter): (s.approve() if o is s.list else s.grid.currentItem() and s.open(s.grid.currentItem().data(Qt.UserRole))); return True
        return super().eventFilter(o, e)

    # ---------- 表示 ----------
    def names(s): return [f["name"] for f in s.s.frames(s.roll)]
    def thumb(s, n):
        if n not in s.th: s.th[n] = QPixmap.fromImage(to_qimage(s.s.render(n, 360)[0]))
        return s.th[n]
    def load(s, roll):
        s.roll = roll; s.cur = None; s.statusBar().clearMessage(); s.busy = True; [x.setChecked(bool(s.s.mirror.get(roll))) for x in (s.mir1, s.mir2)]; [x.setChecked(bool(s.s.perf.get(roll))) for x in (s.pf1, s.pf2)]; s.grid.clear()
        for n in s.names(): i = QListWidgetItem(); i.setData(Qt.UserRole, n); s.grid.addItem(i)
        s.busy = False; s.counts(); s.refill(); s.mode(s.stack.currentIndex()); s.sel_text()
    def counts(s):
        st = [s.s.status(n) for n in s.names()]; k = s.filt.currentIndex(); s.filt.blockSignals(True); s.filt.clear()
        for key, t in ((None, "すべて"), ("review", "要確認"), ("est", "一部推定"), ("auto", "自動"), ("done", "確認済み")): s.filt.addItem(f"{t}({len(st) if key is None else st.count(key)})", key)
        s.filt.setCurrentIndex(max(k, 0)); s.filt.blockSignals(False); r = st.count("review"); s.count.setText(f"{len(st)}コマ　" + (f"<span style='color:{C['review']}'>! 要確認 {r}</span>" if r else f"<span style='color:{C['ok']}'>✓ 要確認なし</span>"))
    def refill(s):
        key = s.filt.currentData(); keep = s.cur; s.list.blockSignals(True); s.list.clear(); ns = [n for n in s.names() if key is None or s.s.status(n) == key]
        for n in ns: i = QListWidgetItem(); i.setData(Qt.UserRole, n); s.list.addItem(i)
        s.list.blockSignals(False)
        if ns: s.list.setCurrentRow(ns.index(keep) if keep in ns else 0)
    def mode(s, i):
        s.stack.setCurrentIndex(i); (s.tab1, s.tab2)[i].setChecked(True); (s.grid, s.list)[i].setFocus()
        if i: s.arrange(); s.cur and s.show_frame(s.cur)
        else: s.grid.viewport().update()
    def open(s, n):
        s.filt.setCurrentIndex(0); s.mode(1); s.list.setCurrentRow(s.names().index(n))
    def arrange(s):  # 横に広い画面では左右、それ以外は上下に並べる
        w, h = s.split.width(), s.split.height(); o = Qt.Horizontal if w > 1.75 * h else Qt.Vertical
        if s.split.orientation() != o: s.split.setOrientation(o); s.split.setSizes([1000, 1000])
    def resizeEvent(s, e): super().resizeEvent(e); QTimer.singleShot(0, s.arrange)
    def show_frame(s, n):
        s.cur = n; f, t = s.s.by[n], s.s.st[n]; s.busy = True; s.strip.show_frame(n); img, g = s.s.render(n, 1040); s.res.px = QPixmap.fromImage(to_qimage(img)); s.res.update()
        label, col, mk = STATUS[s.s.status(n)]; s.name.setText(n); s.badge.setText(f"<span style='color:{col};font-weight:600'>{mk} {label}</span>"); s.why.setText(s.explain(n) + ("フィルムの端が写っていない部分は黒になります。" if f["missing"] and s.s.perf.get(s.roll) else ""))
        for k, v in (("gamma", g), ("black", t["black"]), ("white", t["white"])): s.sl[k][0].setValue(round(v * 100)); s.sl[k][1].setText(("自動 " if k == "gamma" and t["gamma"] is None else "") + (f"{v:.2f}" if k == "gamma" else f"{v * 100:+.0f}"))
        s.okb.setEnabled(s.s.status(n) in ("review", "est", "manual")); s.skip.setChecked(t["skip"]); s.back.setEnabled(s.s.moved(n)); e = s.s.edges(n); s.info.setText(f"切り出し {e['R']['pos'] - e['L']['pos'] - .2:.2f} × {D + 2 * EDGE if s.s.perf.get(s.roll) else e['B']['pos'] - e['T']['pos'] - .2:.2f} mm\n送り穴 {f['holes']}個　ずれ {f['rms']:.3f} mm"); s.busy = False
    def explain(s, n):
        st, f = s.s.status(n), s.s.by[n]; dim = "とても薄いコマです。" if f["empty"] else ""
        if st == "off": return "このコマは書き出しません。"
        if st == "done": return "枠を確認しました。"
        if s.s.moved(n): return "手で調整した枠です。" + ("よければ確定してください。" if st == "review" else "")
        w = f["auto"]["why"]
        if st == "review":
            return dim + ("ほかの位置とも似ていて、コマの位置を決めきれません。" if "次点" in w else "左右の縁がはっきり写っていません。") + "枠が合っていれば確定、ずれていれば枠を左右にドラッグして合わせてください。"
        if st == "est": return dim + ("片側の縁が弱いため、反対側の縁とほかのコマの長さから推定しました。" if "辺は" in w else "上下の辺は、ほかのコマの値を使いました。" if "上下辺" in w else "ほかのコマとの位置関係を使って決めました。")
        return "四辺とも検出できました。"
    def sel_text(s): k = len(s.grid.selectedItems()); s.sel.setText(f"　{k}コマを選択中" if k else "　コマを選んで向きをそろえます(Shift・Ctrlで複数選択、ダブルクリックで開く)")

    # ---------- 操作 ----------
    def touch(s, ns, thumbs=True):
        for n in ns: s.th.pop(n, None) if thumbs else None
        s.counts(); s.list.viewport().update(); s.grid.viewport().update()
        if s.cur and s.stack.currentIndex(): s.show_frame(s.cur)
    def target(s): return [i.data(Qt.UserRole) for i in s.grid.selectedItems()] if s.stack.currentIndex() == 0 else [s.cur] if s.cur else []
    def rotate(s, k):
        ns = s.target()
        if not ns: return s.statusBar().showMessage("回転するコマを選んでください。", 4000)
        s.s.push(ns)
        for n in ns: s.s.st[n]["turns"] = (s.s.st[n]["turns"] + k) % 4
        s.touch(ns)
    def rot_rest(s):
        a = s.names(); ns = a[a.index(s.cur):]; s.s.push(ns)
        for n in ns: s.s.st[n]["turns"] = s.s.st[s.cur]["turns"]
        s.touch(ns); s.statusBar().showMessage(f"{ns[0]} から {len(ns)}コマを同じ向きにしました。Ctrl+Z で戻せます。", 6000)
    def xsign(s): return (-1 if s.s.mirror.get(s.roll) else 1) * (-1 if s.cur and s.s.st[s.cur]["turns"] == 2 else 1)   # ネガの表示も仕上がりの向きに合わせる
    def cand_now(s):
        t = s.s.st[s.cur]; e = s.s.edges(s.cur); c = (e["L"]["pos"] + e["R"]["pos"]) / 2; cs = s.s.by[s.cur]["cands"]; return t["cand"] if t["cand"] is not None else int(np.argmin([abs(x["c"] - c) for x in cs]))
    def shift(s, d):
        if s.cur: d *= s.xsign(); i = s.cand_now() + d; 0 <= i < len(s.s.by[s.cur]["cands"]) and s.pick(i)
    def pick(s, i): t = s.s.st[s.cur]; s.s.push([s.cur]); t.update(cand=i, off=dict(L=0., R=0., T=0., B=0.), ok=False); s.touch([s.cur])
    def drag(s, k, x):
        b = s.s.base(s.cur)["edges"][k]["pos"]; s.s.st[s.cur]["off"][k] = float(np.clip(x - b, -3, 3)); s.s.st[s.cur]["ok"] = False; s.show_frame(s.cur)
    def reset_box(s): s.s.push([s.cur]); s.s.st[s.cur].update(cand=None, off=dict(L=0., R=0., T=0., B=0.), ok=False); s.touch([s.cur])
    def approve(s):
        if s.fa.isChecked(): return s.fa.setChecked(False)
        if not s.okb.isEnabled(): return
        if not s.cur: return
        a = s.names(); i = a.index(s.cur); s.s.push([s.cur]); s.s.st[s.cur]["ok"] = True; nxt = [n for n in a[i + 1:] + a[:i] if s.s.status(n) == "review"]; done = s.cur
        if nxt: s.cur = nxt[0]
        s.touch([done], False); s.refill(); s.statusBar().showMessage(f"{done} を確定しました。" + (f"残りの要確認は {len(nxt)}コマです。" if nxt else "要確認のコマはもうありません。"), 6000)
    def tone(s, k, z):
        if s.busy or not s.cur: return
        s.s.st[s.cur][k] = z / 100; s.show_frame(s.cur); s.th.pop(s.cur, None); s.list.viewport().update()
    def tone_reset(s): s.s.push([s.cur]); s.s.st[s.cur].update(gamma=None, black=0., white=0.); s.touch([s.cur])
    def tone_all(s):
        ns = s.names(); s.s.push(ns); t = s.s.st[s.cur]
        for n in ns: s.s.st[n].update(gamma=t["gamma"], black=t["black"], white=t["white"])
        s.touch(ns)
    def set_skip(s, v):
        if not s.busy and s.cur: s.s.push([s.cur]); s.s.st[s.cur]["skip"] = v; s.touch([s.cur], False)
    def set_mirror(s, v):
        if s.busy: return
        s.s.mirror[s.roll] = v; s.busy = True; s.mir1.setChecked(v); s.mir2.setChecked(v); s.busy = False; s.touch(s.names())
    def set_perf(s, v):
        if s.busy: return
        s.s.perf[s.roll] = v; s.busy = True; s.pf1.setChecked(v); s.pf2.setChecked(v); s.busy = False; s.touch(s.names()); s.statusBar().showMessage(f"{len(s.names())}コマすべてを、" + ("パーフォレーションまで含めて切り出します。" if v else "画像の部分だけ切り出します。"), 6000)
    def set_cell(s, v): s.cell = v; s.grid.doItemsLayout()
    def undo(s, r): ns = s.s.step(*((s.s.redo, s.s.undo) if r else (s.s.undo, s.s.redo))); s.touch(ns)

    # ---------- 書き出し・状態の例 ----------
    def export_dialog(s):
        st = [s.s.status(n) for n in s.names()]; r, o = st.count("review"), st.count("off"); d = QDialog(s); d.setWindowTitle("書き出し"); d.setMinimumWidth(500); v = QVBoxLayout(d); v.setContentsMargins(22, 20, 22, 18); v.setSpacing(12); ttl = lab(f"{len(st) - o - r}コマを書き出します", "name"); v.addWidget(ttl)
        if r:
            v.addWidget(lab(f"<span style='color:{C['review']}'>! まだ確認していないコマが {r}コマあります。</span>枠がずれている可能性があります。", wrap=True)); c = QComboBox(); c.addItems([f"確認していない {r}コマを除いて書き出す", "すべて書き出す"]); c.currentIndexChanged.connect(lambda i: ttl.setText(f"{len(st) - o - (0 if i else r)}コマを書き出します")); v.addWidget(c)
        f = QFormLayout(); f.setHorizontalSpacing(16); f.setVerticalSpacing(9); fm = QComboBox(); fm.addItems(["JPEG(品質 94)", "TIFF 16bit"]); cf = QComboBox(); cf.addItems(["番号を付けて残す", "上書きする", "書き出さない"]); f.addRow("切り出す範囲", lab("パーフォレーションまで含める" if s.s.perf.get(s.roll) else "画像の部分だけ")); f.addRow("保存先", row(lab(f"…\\{s.roll}\\positive"), None, btn("変更…", lambda: None))); f.addRow("形式", fm); f.addRow("同じ名前があるとき", cf); v.addLayout(f); v.addSpacing(4)
        def go(): d.accept(); s.statusBar().showMessage("モックのため、ファイルは書き出していません。", 6000)
        def rev(): d.reject(); s.mode(1); s.filt.setCurrentIndex(1)
        v.addLayout(row(*([btn("要確認のコマを見る", rev)] if r else []), None, btn("やめる", d.reject), btn("書き出す", go, "primary"))); return d
    def export(s): s.export_dialog().exec()
    def demo_busy(s):
        s.prog.setMaximum(len(s.names())); s.prog.show(); s.bi = 0; s.exp.setEnabled(False); s.bt = QTimer(s)
        def tick():
            s.bi += 1; s.prog.setValue(s.bi); s.count.setText(f"解析しています {s.bi} / {len(s.names())}")
            if s.bi >= len(s.names()): s.bt.stop(); s.prog.hide(); s.exp.setEnabled(True); s.counts()
        s.bt.timeout.connect(tick); s.bt.start(180)
    def demo_fail(s, on):
        s.mode(1); s.failp.setVisible(on); s.split.setVisible(not on); [w.setVisible(not on) for w in (s.prev, s.next)]
        if on and s.roll == "fs002": s.filt.setCurrentIndex(0); s.list.setCurrentRow(s.names().index("IMG_0495"))
        s.okb.setEnabled(on or s.okb.isEnabled())
        if on: s.name.setText("IMG_0495"); s.badge.setText(f"<span style='color:{C['review']};font-weight:600'>! 枠を検出できません</span>"); s.why.setText("(表示例)送り穴を十分に見つけられませんでした。コマの四隅に丸を合わせて確定してください。フィルムの反りは補正されません。")
        elif s.cur: s.show_frame(s.cur)


def dress(app):
    app.setStyle("Fusion"); p = QPalette(); R = QPalette.ColorRole
    for r, c in ((R.Window, C["panel"]), (R.Base, "#151515"), (R.Button, C["raised"]), (R.Text, C["text"]), (R.WindowText, C["text"]), (R.ButtonText, C["text"]), (R.Highlight, C["sel"]), (R.HighlightedText, C["text"])): p.setColor(r, QColor(c))
    app.setPalette(p); app.setStyleSheet(QSS)


def main():
    app = QApplication(sys.argv); dress(app)
    try: w = Main()
    except Exception as ex: fatal(f"データを読み込めませんでした。\n{type(ex).__name__}: {ex}"); return 1
    w.show()
    try: ctypes.windll.dwmapi.DwmSetWindowAttribute(int(w.winId()), 20, ctypes.byref(ctypes.c_int(1)), 4)   # タイトルバーを暗くする
    except Exception: pass
    sys.exit(app.exec())


if __name__ == "__main__": main()
