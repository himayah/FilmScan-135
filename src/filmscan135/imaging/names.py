"""コマの名前(frame_id)。"""

from __future__ import annotations


def frame_name(photo: str, number: int) -> str:
    """1枚に何コマも写っている写真の、コマの frame_id。| はファイル名に使えないので、写真の名前とは重ならない"""
    return f"{photo}|{number}"


def split_name(name: str) -> tuple[str, int | None]:
    """frame_id → (写真のファイル名, 写真の中での番号)。通常サイズでは、番号は None"""
    photo, bar, number = name.partition("|")
    return photo, int(number) if bar else None
