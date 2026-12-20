from filmscan.app_logic.undo_redo import UndoRedoManager
from filmscan.core.models import (
    CURRENT_SCHEMA_VERSION,
    ColorCorrectionParams,
    ColorType,
    CropTarget,
    FrameType,
    InvertMode,
    MirrorMode,
    NegaPosiType,
    OutputFormat,
    ProcessingSettings,
    SourceImageRef,
)


def _dummy(angle: float) -> ProcessingSettings:
    return ProcessingSettings(
        schema_version=CURRENT_SCHEMA_VERSION,
        source_image=SourceImageRef("x", 1, 1.0),
        frame_type=FrameType.NORMAL,
        film_area_corners=None,
        image_area_corners=None,
        crop_target=CropTarget.FILM_AREA,
        color_type=ColorType.COLOR,
        negapos_type=NegaPosiType.NEGATIVE,
        rotation_angle=angle,
        mirror_mode=MirrorMode.NONE,
        invert_mode=InvertMode.FILM_BASE,
        color_correction=ColorCorrectionParams(),
        output_size_long_edge=4000,
        output_format=OutputFormat.JPEG,
        output_quality=90,
    )


def test_initial_state_has_no_history():
    mgr = UndoRedoManager()
    assert not mgr.can_undo()
    assert not mgr.can_redo()


def test_multi_level_undo_redo():
    s0, s1, s2 = _dummy(0.0), _dummy(1.0), _dummy(2.0)
    mgr = UndoRedoManager()
    mgr.push(s0, s1)
    mgr.push(s1, s2)

    assert mgr.undo() == s1
    assert mgr.undo() == s0
    assert not mgr.can_undo()

    assert mgr.redo() == s1
    assert mgr.redo() == s2
    assert not mgr.can_redo()


def test_push_clears_redo_stack():
    s0, s1, s2 = _dummy(0.0), _dummy(1.0), _dummy(2.0)
    mgr = UndoRedoManager()
    mgr.push(s0, s1)
    mgr.undo()
    assert mgr.can_redo()

    mgr.push(s0, s2)
    assert not mgr.can_redo()
