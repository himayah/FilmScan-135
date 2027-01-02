"""手動の指定とフォルダの設定の保存(設計書8.1)。

置き場所は、写真のフォルダの filmscan135.json。書けなければ、アプリのデータの置き場所(paths.local_data)の sidecars/。
読めなかったファイルは上書きしない。
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..core.exceptions import SettingsSaveError
from ..core.models import FrameSettings, RollSettings, ToneSettings
from ..imaging.constants import FORMATS, FULL
from ..imaging.saver import EXTENSIONS, ON_CONFLICT
from .paths import local_data

log = logging.getLogger(__name__)

NAME = "filmscan135.json"
APP = "filmscan135"
# 検出の方式を変えたら上げる。そのときは必ず、前の版を読む処理(辺を動かしたコマの approved を外す)を _parse に足すこと。
# 足さないと、前の版の設定がすべて「壊れている」扱いになる。1 は使われなかった旧設計なので読まない
VERSION = 4
QUAD_VERSION = 4  # 送り穴のないフィルム。前の版のアプリは読めないので、「新しい版で作られた」と扱わせる
HALF_VERSION = 3
FULL_VERSION = 2  # 通常サイズのフォルダ。中身は2のままなので、前の版のアプリでも読めるように、2と書く

# 手で指定できる範囲(GUI設計書5.2、5.3)
GAMMA, BLACK, WHITE = (0.6, 2.4), (-0.2, 0.4), (-0.2, 0.6)
EDGE_MM = 3.0

_ERRORS = "surrogatepass"  # Windows のファイル名には、UTF-8 で表せないものがありうる


@dataclass(frozen=True)
class Source:
    """設定を決めたときの写真。差し替えに気づくため"""

    bytes: int
    size: tuple[int, int]  # 読み込んだ画像の幅・高さ


@dataclass(frozen=True)
class Item:
    settings: FrameSettings
    source: Source | None = None


@dataclass(frozen=True)
class Loaded:
    roll: RollSettings = field(default_factory=RollSettings)
    items: dict[str, Item] = field(default_factory=dict)
    can_save: bool = True  # False なら、このフォルダでは保存しない
    too_new: bool = False  # 新しい版のアプリで作られていた
    kept: tuple[Path, ...] = ()  # 読めなかったので残したファイル。名前を変えられたら、変えた後の名前
    move: bool = False  # 予備の場所のファイルが残っている。保存し直して、写真のフォルダへ移す


class _TooNew(Exception):
    pass


class Sidecar:
    def __init__(self, folder: Path):
        self.folder = os.path.abspath(folder)
        self.path = Path(self.folder) / NAME
        key = hashlib.sha256(self.folder.lower().encode("utf-8", _ERRORS)).hexdigest()[:16]
        self.spare = local_data() / "sidecars" / f"{key}.json"

    def exists(self) -> bool:
        return self.path.exists() or self.spare.exists()

    def load(self) -> Loaded:
        """両方の場所を調べ、保存した日時の新しい方を使う"""
        found, kept, can_save, too_new = [], [], True, False
        for path in (self.path, self.spare):
            try:
                raw = path.read_bytes()
            except FileNotFoundError:
                continue
            except OSError as ex:  # 中身は無事かもしれないので、名前も変えない
                log.error("設定を読めない: %s: %s", path, ex)
                kept.append(path)
                can_save = False
                continue
            try:
                found.append(_parse(raw))
            except _TooNew:
                log.error("新しい版で作られた設定: %s", path)
                too_new = True
            except (ValueError, OverflowError, RecursionError) as ex:
                log.error("設定が壊れている: %s: %s", path, ex)
                moved = _set_aside(path)
                kept.append(moved or path)
                can_save = can_save and moved is not None
        if too_new:
            return Loaded(can_save=False, too_new=True, kept=tuple(kept))
        if not found:
            return Loaded(can_save=can_save, kept=tuple(kept))
        # 日時が同じなら予備の方。写真のフォルダに保存できたときは予備を消すので、残っていれば、そちらが後
        _, roll, items = max(reversed(found), key=lambda x: x[0])
        return Loaded(roll, items, can_save, kept=tuple(kept), move=self.spare.exists())

    def save(self, roll: RollSettings, items: dict[str, Item]) -> Path:
        """保存した場所を返す。どちらの場所にも書けないか、読み直せない値があれば SettingsSaveError"""
        data = {
            "schema_version": _version(roll),
            "app": APP,
            "saved_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "roll_settings": _roll_json(roll),
            "frames": {name: _item_json(item) for name, item in items.items()},
        }
        try:
            _write(self.path, data)
        except (TypeError, ValueError) as ex:
            log.error("設定に、読み直せない値がある: %s", ex)
            raise SettingsSaveError(f"読み直せない値がある: {ex}") from ex
        except OSError as ex:
            log.warning("写真のフォルダに設定を保存できないので、予備の場所に保存する: %s", ex)
            try:
                self.spare.parent.mkdir(parents=True, exist_ok=True)
                _write(self.spare, data | {"folder": self.folder})
            except OSError as ex2:
                raise SettingsSaveError(f"{self.path}: {ex} / {self.spare}: {ex2}") from ex2
            return self.spare
        try:
            self.spare.unlink(missing_ok=True)
        except OSError as ex:  # 日時が古いので、次に読むときは使われない
            log.warning("予備の設定を消せない: %s", ex)
        return self.path


def _version(roll: RollSettings) -> int:
    if roll.film_format == FULL.name:
        return FULL_VERSION
    return QUAD_VERSION if FORMATS[roll.film_format].film else HALF_VERSION


def check_roll(r: RollSettings) -> None:
    """保存して読み直せる値か。違えば ValueError"""
    _parse_roll(_roll_json(r))


def _set_aside(path: Path) -> Path | None:
    """壊れたファイルを、名前を変えて残す。変えられなければ None"""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for n in range(1, 100):
        to = path.with_name(f"{path.name}.broken-{stamp}" + (f"-{n}" if n > 1 else ""))
        if to.exists():  # Mac の os.rename は、同じ名前のファイルを黙って上書きする
            continue
        try:
            os.rename(path, to)
            return to
        except FileExistsError:
            continue
        except OSError as ex:
            log.error("壊れた設定の名前を変えられない: %s", ex)
            break
    return None


def _write(path: Path, data: dict) -> None:
    raw = json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False).encode("utf-8", _ERRORS)
    _parse(raw)  # 自分で読めないものを書くと、次に開いたときに設定がすべて失われる。前のファイルを残して止まる
    part = path.with_name(path.name + ".part")
    try:
        with open(part, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())  # 置き換えた直後に電源が切れても、空のファイルにならないように
        os.replace(part, path)
    finally:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass


# ---------------------------------------------------------------- 書く。既定値と同じ項目は書かない


def _different(x, default, names) -> dict:
    return {n: v for n in names if (v := getattr(x, n)) != getattr(default, n)}


def _roll_json(r: RollSettings) -> dict:
    out = _different(r, RollSettings(), ("mirror", "include_perforation", "output_format", "jpeg_quality",
                                         "tiff_bit_depth", "on_conflict", "contact_sheet", "film_format"))
    if r.output_dir is not None:
        out["output_dir"] = str(r.output_dir)
    return out


def _item_json(item: Item) -> dict:
    s = item.settings
    out = {}
    if item.source is not None:
        out["source"] = {"bytes": item.source.bytes, "size": list(item.source.size)}
    out |= _different(s, FrameSettings(), ("center_px", "edge_offset_mm", "quad_px", "approved", "approved_edges_px",
                                           "quarter_turns", "exclude"))
    if tone := _different(s.tone, ToneSettings(), ("gamma", "black", "white")):
        out["tone"] = tone
    return out


# ---------------------------------------------------------------- 読む。型や範囲が合わなければ ValueError


def _parse(raw: bytes) -> tuple[datetime, RollSettings, dict[str, Item]]:
    data = _table(json.loads(raw.decode("utf-8-sig", _ERRORS)), "全体")
    version = _whole(data.get("schema_version"), "schema_version")
    if data.get("app") != APP:
        raise ValueError(f"app: {data.get('app')!r}")
    if version > VERSION:
        raise _TooNew
    if version < FULL_VERSION:
        raise ValueError(f"schema_version: {version}")
    saved_at = datetime.fromisoformat(_text(data.get("saved_at"), "saved_at"))
    if saved_at.tzinfo is None:
        raise ValueError("saved_at に時差がない")
    roll = _parse_roll(_table(data.get("roll_settings", {}), "roll_settings"))
    frames = _table(data.get("frames", {}), "frames")
    return saved_at, roll, {name: _parse_item(name, _table(x, name)) for name, x in frames.items()}


def _parse_roll(x: dict) -> RollSettings:
    return RollSettings(**_read(x, "roll_settings", {
        "mirror": _flag,
        "include_perforation": _flag,
        "output_dir": lambda v, at: Path(_text(v, at)),
        "output_format": lambda v, at: _choice(v, EXTENSIONS, at),
        "jpeg_quality": lambda v, at: _whole(v, at, 1, 95),
        "tiff_bit_depth": lambda v, at: _choice(v, (8, 16), at),
        "on_conflict": lambda v, at: _choice(v, ON_CONFLICT, at),
        "contact_sheet": _flag,
        "film_format": lambda v, at: _choice(v, FORMATS, at),
    }))


def _parse_item(name: str, x: dict) -> Item:
    values = _read(x, name, {
        "source": _parse_source,
        "center_px": _point,
        "edge_offset_mm": _offsets,
        "quad_px": _four_points,
        "approved": _flag,
        "approved_edges_px": _four_points,
        "quarter_turns": lambda v, at: _whole(v, at, 0, 3),
        "tone": _parse_tone,
        "exclude": _flag,
    })
    source = values.pop("source", None)
    return Item(FrameSettings(**values), source)


def _parse_source(x, at: str) -> Source:
    x = _table(x, at)
    size = x.get("size")
    if not isinstance(size, list) or len(size) != 2:
        raise ValueError(f"{at}.size: {size!r}")
    return Source(_whole(x.get("bytes"), at), (_whole(size[0], at, 1), _whole(size[1], at, 1)))


def _parse_tone(x, at: str) -> ToneSettings:
    return ToneSettings(**_read(_table(x, at), at, {
        "gamma": lambda v, at: _number(v, at, *GAMMA),
        "black": lambda v, at: _number(v, at, *BLACK),
        "white": lambda v, at: _number(v, at, *WHITE),
    }))


def _read(x: dict, at: str, readers: dict) -> dict:
    """書かれている項目だけを読む"""
    if unknown := x.keys() - readers.keys():
        log.warning("知らない項目を無視する: %s %s", at, sorted(unknown))
    return {k: read(x[k], f"{at}.{k}") for k, read in readers.items() if k in x}


def _table(x, at: str) -> dict:
    if not isinstance(x, dict):
        raise ValueError(f"{at}: {type(x).__name__}")
    return x


def _text(x, at: str) -> str:
    if not isinstance(x, str):
        raise ValueError(f"{at}: {x!r}")
    return x


def _flag(x, at: str) -> bool:
    if not isinstance(x, bool):
        raise ValueError(f"{at}: {x!r}")
    return x


def _choice(x, choices, at: str):
    if isinstance(x, (bool, list, dict)) or x not in choices:
        raise ValueError(f"{at}: {x!r}")
    return x


def _whole(x, at: str, lo: int = 0, hi: float = math.inf) -> int:
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError(f"{at}: {x!r}")
    return x


def _number(x, at: str, lo: float = -math.inf, hi: float = math.inf) -> float:
    if type(x) not in (int, float) or not math.isfinite(x) or not lo <= x <= hi:
        raise ValueError(f"{at}: {x!r}")
    return float(x)


def _point(x, at: str) -> tuple[float, float]:
    if not isinstance(x, list) or len(x) != 2:
        raise ValueError(f"{at}: {x!r}")
    return _number(x[0], at), _number(x[1], at)


def _four_points(x, at: str) -> list[tuple[float, float]]:
    if not isinstance(x, list) or len(x) != 4:
        raise ValueError(f"{at}: {x!r}")
    return [_point(p, at) for p in x]


def _offsets(x, at: str) -> dict[str, float]:
    x = _table(x, at)
    if x.keys() - set("LRTB"):
        raise ValueError(f"{at}: {x!r}")
    return {k: _number(v, at, -EDGE_MM, EDGE_MM) for k, v in x.items()}
