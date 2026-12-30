import pytest
from unittest.mock import MagicMock

from lorena.config import CameraSettings
from lorena.vision.camera import (
    Camera,
    CameraError,
    list_available_cameras,
    normalize_rotation,
    rotate_frame,
)
from lorena.services.tracking_pipeline import TrackingPipeline


def test_camera_set_index_idle():
    cam_cfg = CameraSettings(index=0)
    cam = Camera(cam_cfg)
    assert cam_cfg.index == 0

    cam.set_index(1)
    assert cam_cfg.index == 1


def test_camera_set_index_while_open():
    cam_cfg = CameraSettings(index=0)
    cam = Camera(cam_cfg)
    cam._cap = MagicMock()  # Simula câmera aberta

    with pytest.raises(CameraError, match="Não é possível alterar a fonte"):
        cam.set_index(2)


def test_tracking_pipeline_set_camera_index():
    cam_cfg = CameraSettings(index=0)
    cam = Camera(cam_cfg)
    mock_detector_factory = MagicMock()
    mock_extractor = MagicMock()

    pipeline = TrackingPipeline(
        camera=cam,
        detector_factory=mock_detector_factory,
        extractor=mock_extractor,
    )

    pipeline.set_camera_index(2)
    assert cam_cfg.index == 2


def test_list_available_cameras_structure():
    # Testa com max_tested pequeno para ser rápido
    cams = list_available_cameras(max_tested=2)
    assert isinstance(cams, list)
    assert len(cams) >= 1
    for idx, name in cams:
        assert isinstance(idx, int)
        assert isinstance(name, str)


def test_threaded_camera_capture_and_release(monkeypatch):
    import numpy as np
    import time
    cam_cfg = CameraSettings(index=0)
    cam = Camera(cam_cfg)

    fake_frame = np.ones((100, 100, 3), dtype=np.uint8) * 120
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, fake_frame)
    mock_cap.get.side_effect = lambda prop: 100.0 if prop in (3, 4) else 30.0

    # Evita abrir dispositivo real
    monkeypatch.setattr("cv2.VideoCapture", lambda *args, **kwargs: mock_cap)

    cam.open()
    assert cam._thread is not None
    assert cam._thread.is_alive()

    # Leitura assíncrona desacoplada
    frame = cam.read(timeout=0.2)
    assert frame is not None
    assert np.array_equal(frame, fake_frame)

    # Parada e liberação de thread
    cam.release()
    assert cam._thread is None
    assert cam._cap is None
    assert cam._latest_frame is None


def test_camera_synchronous_fallback_when_thread_idle():
    import numpy as np
    cam_cfg = CameraSettings(index=0)
    cam = Camera(cam_cfg)

    fake_frame = np.full((10, 10, 3), 42, dtype=np.uint8)
    mock_cap = MagicMock()
    mock_cap.read.return_value = (True, fake_frame)
    cam._cap = mock_cap

    # Sem iniciar thread, read() usa fallback síncrono
    frame = cam.read()
    assert frame is not None
    assert np.array_equal(frame, fake_frame)
    mock_cap.read.assert_called_once()


def test_list_available_cameras_classification(monkeypatch):
    import numpy as np

    class MockCap:
        def __init__(self, idx):
            self.idx = idx
            self._opened = idx in (0, 1)

        def isOpened(self):
            return self._opened

        def set(self, prop, val):
            return True

        def read(self):
            if self.idx == 0:
                # Monocromático / baixa luz
                frame = np.full((10, 10, 3), 4, dtype=np.uint8)
                return True, frame
            elif self.idx == 1:
                # RGB / Colorido
                frame = np.zeros((10, 10, 3), dtype=np.uint8)
                frame[:, :, 0] = 200
                frame[:, :, 1] = 50
                frame[:, :, 2] = 20
                return True, frame
            return False, None

        def release(self):
            self._opened = False

    monkeypatch.setattr("cv2.VideoCapture", lambda idx, *args: MockCap(idx))

    cams = list_available_cameras(max_tested=3)
    assert len(cams) == 2
    # Câmera RGB (1) deve vir antes de Câmera IR/Pouca luz (0)
    assert cams[0][0] == 1
    assert "RGB" in cams[0][1]
    assert cams[1][0] == 0
    assert "IR" in cams[1][1] or "Monocromático" in cams[1][1]


def test_camera_open_with_retries(monkeypatch):
    import numpy as np
    cam_cfg = CameraSettings(index=0)
    cam = Camera(cam_cfg)

    call_count = 0
    fake_frame = np.full((10, 10, 3), 100, dtype=np.uint8)

    class MockFlakyCap:
        def __init__(self):
            nonlocal call_count
            call_count += 1
            # Falha nas primeiras 2 tentativas, sucesso na 3ª
            self._opened = (call_count >= 3)

        def isOpened(self):
            return self._opened

        def set(self, prop, val):
            return True

        def get(self, prop):
            return 30.0

        def read(self):
            return True, fake_frame

        def release(self):
            self._opened = False

    monkeypatch.setattr("cv2.VideoCapture", lambda *args: MockFlakyCap())
    monkeypatch.setattr("time.sleep", lambda s: None)

    cam.open()
    assert cam._cap is not None
    assert cam._cap.isOpened()
    cam.release()


def test_capture_worker_resilient_to_cv2_error(monkeypatch):
    import cv2
    import numpy as np
    import time

    cam_cfg = CameraSettings(index=0)
    cam = Camera(cam_cfg)

    fake_frame = np.full((10, 10, 3), 100, dtype=np.uint8)
    error_raised = False

    class MockCapWithCv2Error:
        def isOpened(self):
            return True

        def set(self, prop, val):
            return True

        def get(self, prop):
            return 30.0

        def read(self):
            nonlocal error_raised
            if not error_raised:
                error_raised = True
                raise cv2.error("assertion failed: _step >= minstep")
            return True, fake_frame

        def release(self):
            pass

    monkeypatch.setattr("cv2.VideoCapture", lambda *args: MockCapWithCv2Error())

    cam.open()
    # Aguarda o worker processar a exceção e em seguida o frame válido
    frame = cam.read(timeout=0.5)
    assert frame is not None
    assert np.array_equal(frame, fake_frame)
    cam.release()


def test_list_available_cameras_bright_ir_sensor_classified_as_ir(monkeypatch):
    """Garante que sensores monocromáticos/IR mesmo com alta exposição (luma > 15) não sejam falsamente categorizados como RGB."""
    import numpy as np

    class MockCap:
        def __init__(self, idx):
            self.idx = idx
            self._opened = (idx == 0)

        def isOpened(self):
            return self._opened

        def set(self, prop, val):
            return True

        def read(self):
            # Alta exposição (luma = 80), mas perfeitamente monocromático (canais B=G=R)
            frame = np.full((10, 10, 3), 80, dtype=np.uint8)
            return True, frame

        def release(self):
            self._opened = False

    monkeypatch.setattr("cv2.VideoCapture", lambda idx, *args: MockCap(idx))

    cams = list_available_cameras(max_tested=1)
    assert len(cams) == 1
    assert cams[0][0] == 0
    # Deve ser classificado como IR e NÃO como RGB
    assert "RGB" not in cams[0][1]
    assert "IR" in cams[0][1] or "Monocromático" in cams[0][1]


def test_list_available_cameras_early_break(monkeypatch):
    """Garante que a sondagem é interrompida no primeiro índice que falhar, sem testar índices superiores inexistentes."""
    import numpy as np

    tested_indices = []

    class MockCap:
        def __init__(self, idx):
            tested_indices.append(idx)
            # Câmera 0 abre, Câmera 1 falha
            self._opened = (idx == 0)

        def isOpened(self):
            return self._opened

        def set(self, prop, val):
            return True

        def read(self):
            frame = np.zeros((10, 10, 3), dtype=np.uint8)
            frame[:, :, 0] = 200
            frame[:, :, 1] = 50
            return True, frame

        def release(self):
            pass

    monkeypatch.setattr("cv2.VideoCapture", lambda idx, *args: MockCap(idx))

    cams = list_available_cameras(max_tested=4)
    assert len(cams) == 1
    assert cams[0][0] == 0
    # Verificou índice 0, falhou no 1, e NÃO testou 2 nem 3
    assert 0 in tested_indices
    assert 1 in tested_indices
    assert 2 not in tested_indices
    assert 3 not in tested_indices


@pytest.mark.unit
@pytest.mark.parametrize(
    "raw,expected",
    [
        (0, 0),
        (90, 90),
        (180, 180),
        (270, 270),
        (360, 0),
        (-90, 270),
    ],
    ids=["0deg", "90deg", "180deg", "270deg", "360-wraps", "neg90-wraps"],
)
def test_normalize_rotation_valid(raw, expected):
    assert normalize_rotation(raw) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    "invalid",
    [45, -15, True, False, "90"],
    ids=["45deg", "neg15deg", "bool-true", "bool-false", "str-90"],
)
def test_normalize_rotation_invalid_raises(invalid):
    with pytest.raises(ValueError, match="Rotação inválida"):
        normalize_rotation(invalid)


@pytest.mark.unit
def test_camera_settings_rotation_validation():
    assert CameraSettings(rotation=-90).rotation == 270
    assert CameraSettings(rotation=45).rotation == 0  # type: ignore[arg-type]


@pytest.mark.unit
@pytest.mark.parametrize(
    "degrees,expected_shape,expected_tl",
    [
        (0, (2, 3, 3), 1),
        (90, (3, 2, 3), 4),
        (180, (2, 3, 3), 6),
        (270, (3, 2, 3), 3),
    ],
    ids=["0deg-bypass", "90deg-cw", "180deg", "270deg-ccw"],
)
def test_rotate_frame_orientation_and_bypass(degrees, expected_shape, expected_tl):
    import numpy as np

    frame = np.arange(1, 7, dtype=np.uint8).reshape(2, 3, 1)
    frame = np.repeat(frame, 3, axis=2)

    out = rotate_frame(frame, degrees)
    if degrees == 0:
        assert out is frame
    assert out.shape == expected_shape
    assert int(out[0, 0, 0]) == expected_tl


@pytest.mark.unit
def test_camera_set_rotation_idle_and_while_open():
    cam_cfg = CameraSettings(index=0, rotation=0)
    cam = Camera(cam_cfg)

    cam.set_rotation(90)
    assert cam_cfg.rotation == 90

    cam._cap = MagicMock()
    with pytest.raises(CameraError, match="Não é possível alterar a rotação"):
        cam.set_rotation(180)


@pytest.mark.unit
def test_camera_reads_rotated_frame_sync_and_threaded(monkeypatch):
    import numpy as np

    frame = np.arange(1, 7, dtype=np.uint8).reshape(2, 3, 1)
    frame = np.repeat(frame, 3, axis=2)

    # Fallback síncrono
    cam_sync = Camera(CameraSettings(index=0, rotation=90))
    mock_cap = MagicMock()
    mock_cap.read.return_value = (True, frame)
    cam_sync._cap = mock_cap
    out_sync = cam_sync.read()
    assert out_sync is not None
    assert out_sync.shape == (3, 2, 3)
    assert int(out_sync[0, 0, 0]) == 4

    # Captura em thread dedicada
    cam_async = Camera(CameraSettings(index=0, rotation=180))
    mock_cap_async = MagicMock()
    mock_cap_async.isOpened.return_value = True
    mock_cap_async.read.return_value = (True, frame)
    mock_cap_async.get.return_value = 30.0
    monkeypatch.setattr("cv2.VideoCapture", lambda *args, **kwargs: mock_cap_async)

    cam_async.open()
    try:
        out_async = cam_async.read(timeout=0.3)
        assert out_async is not None
        assert out_async.shape == (2, 3, 3)
        assert int(out_async[0, 0, 0]) == 6
    finally:
        cam_async.release()


@pytest.mark.unit
def test_tracking_pipeline_set_camera_rotation():
    cam_cfg = CameraSettings(index=0, rotation=0)
    cam = Camera(cam_cfg)
    pipeline = TrackingPipeline(
        camera=cam,
        detector_factory=MagicMock(),
        extractor=MagicMock(),
    )

    pipeline.set_camera_rotation(270)
    assert cam_cfg.rotation == 270



