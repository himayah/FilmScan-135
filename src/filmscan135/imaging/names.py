"""コマの名前(frame_id)。"""

from __future__ import annotations


def frame_name(photo: str, number: int) -> str:
    """1枚に何コマも写っている写真の、コマの frame_id。写真の名前は拡張子で終わるので、重ならない"""
    return f"{photo}|{number}"


def split_name(name: str) -> tuple[str, int | None]:
    """frame_id → (写真のファイル名, 写真の中での番号)。通常サイズでは、番号は None"""
    photo, bar, number = name.rpartition("|")
    if not bar or not number.isdecimal():  # Mac では、写真の名前にも | を使える。写真なら、必ず拡張子で終わる
        return name, None
    return photo, int(number)
