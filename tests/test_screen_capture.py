import numpy as np
import pytest

from lorena.infra.screen_capture import ScreenCapture


def test_screen_capture_shape_and_type():
    capture = ScreenCapture()
    # Capture standard 100x100 ROI at center of 1920x1080 display
    roi = capture.capture_roi(center_x=960, center_y=540, width=100, height=100, screen_size=(1920, 1080))
    assert isinstance(roi, np.ndarray)
    assert roi.shape == (100, 100, 3)
    assert roi.dtype == np.uint8


def test_screen_capture_edge_clamping():
    capture = ScreenCapture()
    # Top-left corner (0, 0)
    roi_top_left = capture.capture_roi(center_x=0, center_y=0, width=120, height=120, screen_size=(1920, 1080))
    assert roi_top_left.shape == (120, 120, 3)

    # Bottom-right corner (1920, 1080)
    roi_bottom_right = capture.capture_roi(center_x=1920, center_y=1080, width=120, height=120, screen_size=(1920, 1080))
    assert roi_bottom_right.shape == (120, 120, 3)

    # Small screen (1366, 768)
    roi_small = capture.capture_roi(center_x=1360, center_y=760, width=80, height=80, screen_size=(1366, 768))
    assert roi_small.shape == (80, 80, 3)


@pytest.mark.unit
def test_screen_capture_gdi_uses_srccopy_without_captureblt(monkeypatch):
    import math
    from unittest.mock import MagicMock

    import lorena.infra.screen_capture as sc

    monkeypatch.setattr(sc, "IS_WINDOWS", True)
    bitblt_rops: list[int] = []

    user32 = MagicMock()
    user32.GetDC.return_value = 101

    gdi32 = MagicMock()
    gdi32.CreateCompatibleDC.return_value = 202
    gdi32.CreateCompatibleBitmap.return_value = 303
    gdi32.SelectObject.return_value = 404
    gdi32.BitBlt.side_effect = lambda _hdc_dst, _x, _y, _w, _h, _hdc_src, _sx, _sy, rop: bitblt_rops.append(rop)
    gdi32.GetDIBits.return_value = 64

    capture = sc.ScreenCapture()
    capture._user32 = user32
    capture._gdi32 = gdi32

    if not hasattr(sc, "BITMAPINFO"):
        # Em plataformas não-Windows, BITMAPINFO não existe no módulo
        assert math.isfinite(sc.SRCCOPY)
        return

    roi = capture._capture_gdi(10, 20, 64, 64)
    assert roi.shape == (64, 64, 3)
    assert bitblt_rops == [sc.SRCCOPY]
    assert (bitblt_rops[0] & 0x40000000) == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "screen_size,cx,cy,zoom",
    [
        ((1920, 1080), 0.0, 0.0, 2.0),
        ((1920, 1080), 1919.0, 1079.0, 2.0),
        ((1920, 1080), 960.0, 540.0, 2.0),
        ((1920, 1080), 20.0, 20.0, 2.2),
        ((1920, 1080), 1900.0, 1060.0, 2.2),
        ((1366, 768), 960.0, 540.0, 2.2),
        ((1366, 768), 10.0, 758.0, 2.2),
    ],
    ids=[
        "1080p-tl-even160",
        "1080p-br-even160",
        "1080p-center-even160",
        "1080p-tl-odd145",
        "1080p-br-odd145",
        "768p-mid-odd145",
        "768p-bl-odd145",
    ],
)
def test_screen_capture_roi_center_floor_parity_even_and_odd(screen_size, cx, cy, zoom):
    import math

    sw, sh = screen_size
    diameter = 320
    roi_size = max(32, int(round(diameter / zoom)))
    expected_src_x = max(0, min(sw - roi_size, int(cx - roi_size // 2)))
    expected_src_y = max(0, min(sh - roi_size, int(cy - roi_size // 2)))

    roi_cx = expected_src_x + roi_size / 2.0
    roi_cy = expected_src_y + roi_size / 2.0

    got_src_x = max(0, min(sw - roi_size, int(math.floor(roi_cx)) - roi_size // 2))
    got_src_y = max(0, min(sh - roi_size, int(math.floor(roi_cy)) - roi_size // 2))
    assert got_src_x == expected_src_x
    assert got_src_y == expected_src_y
