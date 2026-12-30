import numpy as np
import pytest

from lorena.ui.camera_preview import CameraPreview, prepare_preview_frame


@pytest.mark.ui
def test_camera_preview_widget_lifecycle(tk_root, monkeypatch):
    monkeypatch.setattr(CameraPreview, "_worker", lambda self: self._stop_event.wait(timeout=0.5))

    preview = CameraPreview(tk_root, camera_index=0, width=160, height=120, rotation=90)
    try:
        assert preview.camera_index == 0
        assert preview.rotation == 90
        assert preview._width == 160
        assert preview._height == 120
        assert preview._label is not None

        # Rotação em tempo real não reinicia a thread
        original_thread = preview._thread
        preview.set_rotation(180)
        assert preview.rotation == 180
        assert preview._thread is original_thread

        with pytest.raises(ValueError, match="Rotação inválida"):
            preview.set_rotation(45)

        # Testa troca de índice
        preview.set_camera_index(1)
        assert preview.camera_index == 1

        # Testa parada limpa
        preview.stop()
        assert not preview.is_running
        assert preview._poll_id is None

        # Testa parada idempotente
        preview.stop()
    finally:
        preview.stop()


@pytest.mark.unit
@pytest.mark.parametrize(
    "rotation,has_letterbox",
    [
        (0, False),
        (90, True),
        (180, False),
        (270, True),
    ],
    ids=["0deg-full", "90deg-letterbox", "180deg-full", "270deg-letterbox"],
)
def test_prepare_preview_frame_rotations(rotation, has_letterbox):
    # Frame BGR 4:3 brilhante (diferente do fundo SURFACE (17, 38, 56))
    frame = np.full((120, 160, 3), (20, 100, 220), dtype=np.uint8)
    out = prepare_preview_frame(frame, width=160, height=120, rotation=rotation)

    assert out.shape == (120, 160, 3)
    # Centro sempre contém a cor convertida BGR->RGB (220, 100, 20)
    assert np.array_equal(out[60, 80], np.array([220, 100, 20], dtype=np.uint8))
    # Borda esquerda tem barra escura SURFACE quando em modo retrato (90°/270°)
    edge_expected = np.array([17, 38, 56] if has_letterbox else [220, 100, 20], dtype=np.uint8)
    assert np.array_equal(out[60, 0], edge_expected)

