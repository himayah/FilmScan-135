"""元に戻す・やり直すの履歴(GUI設計書4.2)"""

from filmscan135.app.undo import LIMIT, History


def one(value, name="a", key="x"):
    return {name: {key: value}}


def test_undo_and_redo():
    h = History()
    assert h.next_undo == h.next_redo == h.undo() == h.redo() == {}
    h.push(one(0), one(1))
    h.push(one(1), one(2))
    assert h.next_undo == one(1) and [h.undo(), h.undo(), h.undo()] == [one(1), one(0), {}]
    assert h.next_redo == one(1) and h.next_undo == {}
    assert [h.redo(), h.redo(), h.redo()] == [one(1), one(2), {}]


def test_new_step_discards_redo():
    h = History()
    h.push(one(0), one(1))
    h.undo()
    h.push(one(0), one(5))
    assert h.next_redo == {} and h.undo() == one(0)


def test_limit():
    h = History()
    for i in range(LIMIT + 5):
        h.push(one(i), one(i + 1))
    steps = []
    while h.next_undo:
        steps.append(h.undo())
    assert LIMIT == 100 and len(steps) == 100 and steps[-1] == one(5)


def test_one_drag_is_one_step():
    h, drag = History(), object()
    h.push(one(0), one(1), drag)
    h.push({"a": {"x": 1, "y": 0}, "b": {"x": 7}}, {"a": {"x": 2, "y": 3}, "b": {"x": 8}}, drag)
    h.push(one(2), one(4), drag)
    assert h.undo() == {"a": {"x": 0, "y": 0}, "b": {"x": 7}}
    assert h.redo() == {"a": {"x": 4, "y": 3}, "b": {"x": 8}}
    h.push(one(4), one(5), drag)  # 元に戻す・やり直すをはさんだら、続きとはみなさない
    assert h.undo() == one(4)


def test_other_drags_are_not_merged():
    h = History()
    h.push(one(0), one(1), object())
    h.push(one(1), one(2), object())
    h.push(one(2), one(3))
    h.push(one(3), one(4))
    assert [h.undo() for _ in range(4)] == [one(3), one(2), one(1), one(0)]


def test_drag_back_to_the_start_leaves_nothing():
    h, drag = History(), object()
    h.push(one(9), one(0))
    h.push(one(0), one(1), drag)
    h.push(one(1), one(0), drag)
    assert h.undo() == one(9)
    h.redo()
    h.push(one(0), one(1), drag)
    h.push(one(1), one(0), drag)
    h.push(one(0), one(2), drag)  # 戻った後も続くドラッグは、新しい1手になる
    assert h.undo() == one(0) and h.undo() == one(9)
