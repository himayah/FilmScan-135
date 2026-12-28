"""元に戻す・やり直すの履歴(GUI設計書4.2)。

コマの設定の全体ではなく、変えた項目だけを前後の値で覚える。全体を覚えると、操作のあとで自動的に外れた確定や、
写真の差し替えで捨てた位置まで、関係のない操作を戻したときに復活してしまう。
"""

from __future__ import annotations

from dataclasses import dataclass

LIMIT = 100

Values = dict[str, dict[str, object]]  # コマの名前 → 項目の名前 → 値


@dataclass(frozen=True)
class _Step:
    before: Values
    after: Values
    gesture: object


class History:
    def __init__(self) -> None:
        self._undo: list[_Step] = []
        self._redo: list[_Step] = []
        self._merge = False  # 直前の操作に続けてよい

    @property
    def next_undo(self) -> Values:
        """undo が返す値。なければ空"""
        return self._undo[-1].before if self._undo else {}

    @property
    def next_redo(self) -> Values:
        return self._redo[-1].after if self._redo else {}

    def push(self, before: Values, after: Values, gesture: object = None) -> None:
        """1手を加える。gesture が直前の手と同じなら、1回のドラッグの続きとして1手にまとめる"""
        self._redo.clear()
        if self._merge and gesture is not None and self._undo[-1].gesture == gesture:
            last = self._undo.pop()
            before, after = _join(before, last.before), _join(last.after, after)
            same = {(n, k) for n, v in after.items() for k in v if v[k] == before[n][k]}
            before, after = _without(before, same), _without(after, same)
            if not after:  # ドラッグで元の値に戻った
                self._merge = False
                return
        self._undo.append(_Step(before, after, gesture))
        del self._undo[:-LIMIT]
        self._merge = True

    def undo(self) -> Values:
        """戻す値。なければ空"""
        self._merge = False
        if not self._undo:
            return {}
        self._redo.append(self._undo.pop())
        return self._redo[-1].before

    def redo(self) -> Values:
        self._merge = False
        if not self._redo:
            return {}
        self._undo.append(self._redo.pop())
        return self._undo[-1].after

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()
        self._merge = False


def _join(a: Values, b: Values) -> Values:
    """同じ項目があれば b を使う"""
    return {n: {**a.get(n, {}), **b.get(n, {})} for n in (*a, *(n for n in b if n not in a))}


def _without(values: Values, drop: set[tuple[str, str]]) -> Values:
    kept = {n: {k: x for k, x in v.items() if (n, k) not in drop} for n, v in values.items()}
    return {n: v for n, v in kept.items() if v}
