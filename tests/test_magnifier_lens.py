"""Testes unitários e de UI (headless) da Lente da Lupa 2.0 (prevenção de loops e alinhamento)."""
from __future__ import annotations

import numpy as np
import pytest

from lorena.config import MagnifierSettings
from lorena.domain.models import UITarget
from lorena.infra import platform
from lorena.mapping.filters import FixationStabilizer
from lorena.services.magnifier_controller import MagnifierController, MagnifierState, MagnifierStatus
from lorena.ui.magnifier_lens import MagnifierLens, compute_lens_reticle_pos, project_rect_to_lens


class _RecordingScreenCapture:
    """Mock determinístico de ScreenCapture que grava chamadas e estado da janela."""

    def __init__(self, on_capture=None) -> None:
        self.calls: list[tuple[int, int, int, int, tuple[int, int] | None]] = []
        self._on_capture = on_capture

    def capture_roi(
        self,
        center_x: int,
        center_y: int,
        width: int,
        height: int,
        screen_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        self.calls.append((center_x, center_y, width, height, screen_size))
        if self._on_capture is not None:
            self._on_capture()
        return np.full((height, width, 3), 120, dtype=np.uint8)


@pytest.mark.unit
@pytest.mark.parametrize(
    "screen_size,corner,gaze,zoom",
    [
        ((1920, 1080), (20.0, 20.0), (160.0, 160.0), 2.0),
        ((1920, 1080), (1900.0, 20.0), (1760.0, 160.0), 2.0),
        ((1920, 1080), (20.0, 1060.0), (160.0, 920.0), 2.2),
        ((1920, 1080), (1900.0, 1060.0), (1800.0, 950.0), 2.2),
        ((1920, 1080), (960.0, 540.0), (1000.0, 510.0), 2.2),
        ((1366, 768), (15.0, 15.0), (120.0, 180.0), 2.2),
        ((1366, 768), (1350.0, 750.0), (1210.0, 620.0), 2.0),
    ],
    ids=[
        "1080p-tl-z2.0",
        "1080p-tr-z2.0",
        "1080p-bl-z2.2",
        "1080p-br-z2.2",
        "1080p-center-z2.2",
        "768p-tl-z2.2",
        "768p-br-z2.0",
    ],
)
def test_magnifier_reticle_exact_alignment_corners_and_center(screen_size, corner, gaze, zoom):
    settings = MagnifierSettings(
        enabled=True,
        trigger_mode="dwell",
        trigger_dwell_s=0.5,
        zoom_factor=zoom,
        lens_radius_px=160,
    )
    controller = MagnifierController(settings, screen_size=screen_size)
    stabilizer = FixationStabilizer(radius_px=45.0)

    c_arr = np.array(corner, dtype=float)
    g_arr = np.array(gaze, dtype=float)
    stabilizer(c_arr, 0.0)
    status = controller.update(stabilizer, g_arr, 0.6)
    assert status.state is MagnifierState.ACTIVE
    assert status.roi_center is not None
    assert status.window_pos is not None

    diameter = settings.lens_radius_px * 2
    reticle = compute_lens_reticle_pos(status, diameter)
    assert reticle is not None

    wx, wy = status.window_pos
    expected_lx = max(10.0, min(float(diameter - 10), float(g_arr[0] - wx)))
    expected_ly = max(10.0, min(float(diameter - 10), float(g_arr[1] - wy)))
    assert reticle[0] == pytest.approx(expected_lx, abs=1e-3)
    assert reticle[1] == pytest.approx(expected_ly, abs=1e-3)


@pytest.mark.ui
def test_magnifier_lens_live_refresh_disabled_when_not_excluded(tk_root, monkeypatch):
    monkeypatch.setattr(platform, "exclude_window_from_capture", lambda _hwnd: False)
    capture = _RecordingScreenCapture()
    settings = MagnifierSettings(enabled=True, lens_radius_px=160, ease_duration_ms=80, live_refresh_hz=10.0)
    lens = MagnifierLens(tk_root, (1920, 1080), settings=settings, screen_capture=capture)
    try:
        active = MagnifierStatus(
            state=MagnifierState.ACTIVE,
            center=(960.0, 540.0),
            roi_center=(960.0, 540.0),
            window_pos=(800, 380),
            real_target=(960.0, 540.0),
            zoom_factor=2.2,
            lens_radius_px=160,
        )
        lens.update(active)
        assert len(capture.calls) == 1

        # Completa abertura manualmente sem sleep e força tick de live refresh
        lens._cancel_animation()
        lens._is_opening = False
        lens._is_fully_open = True
        lens._start_live_refresh()
        lens._on_live_refresh_tick(100)

        assert lens._live_job is None
        assert len(capture.calls) == 1
    finally:
        lens.hide()


@pytest.mark.ui
def test_magnifier_lens_withdraws_charging_ring_before_capture_when_not_excluded(tk_root, monkeypatch):
    monkeypatch.setattr(platform, "exclude_window_from_capture", lambda _hwnd: False)
    states_at_capture: list[str] = []
    lens_holder: list[MagnifierLens] = []

    def record_state() -> None:
        states_at_capture.append(lens_holder[0]._win.state())

    capture = _RecordingScreenCapture(on_capture=record_state)
    settings = MagnifierSettings(enabled=True, lens_radius_px=160, ease_duration_ms=80)
    lens = MagnifierLens(tk_root, (1920, 1080), settings=settings, screen_capture=capture)
    lens_holder.append(lens)
    try:
        charging = MagnifierStatus(
            state=MagnifierState.CHARGING,
            center=(500.0, 500.0),
            charge_progress=0.5,
            lens_radius_px=160,
        )
        lens.update(charging)
        assert lens._win.state() == "normal"

        active = MagnifierStatus(
            state=MagnifierState.ACTIVE,
            center=(500.0, 500.0),
            roi_center=(500.0, 500.0),
            window_pos=(340, 340),
            real_target=(500.0, 500.0),
            zoom_factor=2.2,
            lens_radius_px=160,
        )
        lens.update(active)

        assert states_at_capture == ["withdrawn"]
    finally:
        lens.hide()


@pytest.mark.ui
def test_magnifier_lens_live_refresh_bounded_single_timer_and_stops_on_idle(tk_root, monkeypatch):
    monkeypatch.setattr(platform, "exclude_window_from_capture", lambda _hwnd: True)
    capture = _RecordingScreenCapture()
    settings = MagnifierSettings(enabled=True, lens_radius_px=160, ease_duration_ms=80, live_refresh_hz=10.0)
    lens = MagnifierLens(tk_root, (1920, 1080), settings=settings, screen_capture=capture)
    try:
        active = MagnifierStatus(
            state=MagnifierState.ACTIVE,
            center=(960.0, 540.0),
            roi_center=(960.0, 540.0),
            window_pos=(800, 380),
            real_target=(960.0, 540.0),
            zoom_factor=2.2,
            lens_radius_px=160,
        )
        lens.update(active)
        lens._cancel_animation()
        lens._is_opening = False
        lens._is_fully_open = True
        lens._start_live_refresh()
        initial_job = lens._live_job
        assert initial_job is not None

        for _ in range(50):
            lens.update(active)
        assert lens._live_job == initial_job

        lens.hide()
        assert lens._live_job is None
        assert lens._anim_job is None

        calls_after_hide = len(capture.calls)
        lens._on_live_refresh_tick(100)
        assert len(capture.calls) == calls_after_hide
        assert lens._live_job is None
    finally:
        lens.hide()


@pytest.mark.ui
def test_magnifier_lens_rapid_open_close_thrashing_no_dangling_timers(tk_root, monkeypatch):
    monkeypatch.setattr(platform, "exclude_window_from_capture", lambda _hwnd: True)
    capture = _RecordingScreenCapture()
    settings = MagnifierSettings(enabled=True, lens_radius_px=160, ease_duration_ms=80, live_refresh_hz=10.0)
    lens = MagnifierLens(tk_root, (1920, 1080), settings=settings, screen_capture=capture)
    try:
        charging = MagnifierStatus(
            state=MagnifierState.CHARGING,
            center=(600.0, 400.0),
            charge_progress=0.6,
            lens_radius_px=160,
        )
        active = MagnifierStatus(
            state=MagnifierState.ACTIVE,
            center=(600.0, 400.0),
            roi_center=(600.0, 400.0),
            window_pos=(440, 240),
            real_target=(600.0, 400.0),
            zoom_factor=2.2,
            lens_radius_px=160,
        )
        idle = MagnifierStatus(state=MagnifierState.IDLE)

        for _ in range(20):
            lens.update(charging)
            lens.update(active)
            lens.update(idle)

        lens.hide()
        assert lens._anim_job is None
        assert lens._live_job is None
        assert not lens.is_visible
    finally:
        lens.hide()


@pytest.mark.unit
@pytest.mark.parametrize(
    "roi_center,target,zoom,expected",
    [
        ((960.0, 540.0), UITarget(940, 520, 980, 560, "OK", "button"), 2.0, (180.0, 180.0, 260.0, 260.0)),
        ((110.0, 110.0), UITarget(10, 10, 60, 40, "Iniciar", "button"), 2.0, (20.0, 20.0, 120.0, 80.0)),
    ],
    ids=["center-z2.0", "corner-tl-z2.0"],
)
def test_project_rect_to_lens_coordinates(roi_center, target, zoom, expected):
    status = MagnifierStatus(
        state=MagnifierState.ACTIVE,
        center=roi_center,
        roi_center=roi_center,
        zoom_factor=zoom,
        lens_radius_px=220,
    )
    rect = project_rect_to_lens(target, status, diameter=440)
    assert rect is not None
    assert np.allclose(rect, expected, atol=1e-3)


@pytest.mark.ui
def test_magnifier_lens_applies_click_through_and_draws_semantic_targets(tk_root, monkeypatch):
    click_through_calls: list[int] = []
    monkeypatch.setattr(platform, "exclude_window_from_capture", lambda _hwnd: True)
    monkeypatch.setattr(
        platform,
        "enable_window_click_through",
        lambda hwnd: (click_through_calls.append(hwnd) or True),
    )

    capture = _RecordingScreenCapture()
    settings = MagnifierSettings(enabled=True, lens_radius_px=220, zoom_factor=2.0, ease_duration_ms=80)
    lens = MagnifierLens(tk_root, (1920, 1080), settings=settings, screen_capture=capture)
    try:
        assert len(click_through_calls) == 1
        btn_ok = UITarget(940, 520, 1000, 560, "Confirmar envio da mensagem longa", "button")
        btn_cancel = UITarget(1010, 520, 1050, 560, "", "button")
        active = MagnifierStatus(
            state=MagnifierState.ACTIVE,
            center=(960.0, 540.0),
            roi_center=(960.0, 540.0),
            window_pos=(740, 320),
            real_target=(970.0, 540.0),
            zoom_factor=2.0,
            lens_radius_px=220,
            targets=(btn_ok, btn_cancel),
            snapped_target=btn_ok,
        )
        lens.update(active)
        assert len(click_through_calls) == 2

        lens._cancel_animation()
        lens._is_opening = False
        lens._is_fully_open = True
        lens._redraw_active(active)
        assert len(lens._canvas.find_all()) >= 5
    finally:
        lens.hide()
