import math
import numpy as np
import pytest

from lorena.config import MagnifierSettings
from lorena.mapping.filters import FixationStabilizer
from lorena.services.magnifier_controller import (
    MagnifierController,
    MagnifierState,
    ease_in_cubic,
    ease_out_cubic,
)


def test_ease_functions_bounds_and_monotonicity():
    # Bounds: t=0 -> 0 for ease_in, 1 for ease_out; t=1 -> 1 for ease_in, 0 for ease_out
    assert ease_in_cubic(0.0) == pytest.approx(0.0)
    assert ease_in_cubic(1.0) == pytest.approx(1.0)
    assert ease_out_cubic(0.0) == pytest.approx(1.0)
    assert ease_out_cubic(1.0) == pytest.approx(0.0)

    # Clamping for out-of-range t
    assert ease_in_cubic(-0.5) == pytest.approx(0.0)
    assert ease_in_cubic(1.5) == pytest.approx(1.0)
    assert ease_out_cubic(-0.5) == pytest.approx(1.0)
    assert ease_out_cubic(1.5) == pytest.approx(0.0)

    # Monotonicity test
    steps = [i / 20.0 for i in range(21)]
    vals_in = [ease_in_cubic(t) for t in steps]
    vals_out = [ease_out_cubic(t) for t in steps]

    for i in range(len(steps) - 1):
        assert vals_in[i] <= vals_in[i + 1], "ease_in_cubic must be monotonically increasing"
        assert vals_out[i] >= vals_out[i + 1], "ease_out_cubic must be monotonically decreasing"

    # Middle values curvature
    mid_in = ease_in_cubic(0.5)
    assert mid_in == pytest.approx(1.0 - math.pow(0.5, 3))  # 0.875
    mid_out = ease_out_cubic(0.5)
    assert mid_out == pytest.approx(math.pow(0.5, 3))  # 0.125


def test_magnifier_state_machine_charging_and_active():
    settings = MagnifierSettings(
        enabled=True,
        trigger_mode="dwell",
        charge_dwell_s=1.0,
        trigger_dwell_s=1.5,
        zoom_factor=2.2,
        lens_radius_px=130,
        escape_margin_px=60.0,
    )
    controller = MagnifierController(settings)
    stabilizer = FixationStabilizer(radius_px=45.0)

    center = np.array([500.0, 500.0])

    # 1. t=0.0 to t=0.8: Still below charging threshold (< 1.0s) -> IDLE
    stabilizer(center, 0.0)
    status0 = controller.update(stabilizer, center, 0.8)
    assert status0.state == MagnifierState.IDLE
    assert controller.state == MagnifierState.IDLE

    # 2. t=1.2s: Fixation duration is 1.2s (between 1.0s and 1.5s) -> CHARGING
    status1 = controller.update(stabilizer, center, 1.2)
    assert status1.state == MagnifierState.CHARGING
    assert controller.state == MagnifierState.CHARGING
    assert 0.0 < status1.charge_progress < 1.0
    assert status1.center == (500.0, 500.0)

    # 3. t=1.55s: Fixation duration >= 1.5s -> ACTIVE!
    status2 = controller.update(stabilizer, center, 1.55)
    assert status2.state == MagnifierState.ACTIVE
    assert controller.state == MagnifierState.ACTIVE
    assert status2.center == (500.0, 500.0)
    assert status2.zoom_factor == 2.2
    assert status2.charge_progress == 1.0


def test_magnifier_coordinate_remapping():
    settings = MagnifierSettings(zoom_factor=2.0, lens_radius_px=100)
    controller = MagnifierController(settings)

    # Directly activate at center (500, 500)
    controller.center = np.array([500.0, 500.0])
    controller.state = MagnifierState.ACTIVE

    # Looking exactly at lens center -> real target is lens center
    target_center = controller.map_to_real_screen(np.array([500.0, 500.0]))
    assert np.allclose(target_center, [500.0, 500.0])

    # Looking at (550, 500) within the lens: offset is +50 px
    # With zoom 2.0, real target is 500 + 50/2.0 = 525 px
    target_offset = controller.map_to_real_screen(np.array([550.0, 500.0]))
    assert np.allclose(target_offset, [525.0, 500.0])

    # Looking at (460, 480): offset is (-40, -20)
    # Real target is 500 - 40/2 = 480, 500 - 20/2 = 490
    target_neg = controller.map_to_real_screen(np.array([460.0, 480.0]))
    assert np.allclose(target_neg, [480.0, 490.0])


def test_magnifier_escape_behavior():
    settings = MagnifierSettings(
        enabled=True,
        trigger_mode="dwell",
        lens_radius_px=100,
        escape_margin_px=50.0,  # escape radius = 150 px
        escape_hold_s=0.25,
    )
    controller = MagnifierController(settings)
    stabilizer = FixationStabilizer(radius_px=45.0)

    # Activate
    controller.center = np.array([300.0, 300.0])
    controller.state = MagnifierState.ACTIVE

    # Inside lens: dist = 80 px < 150 px -> remains ACTIVE
    inside_pt = np.array([380.0, 300.0])
    status = controller.update(stabilizer, inside_pt, 1.0)
    assert status.state == MagnifierState.ACTIVE

    # Far glance: dist = 250 px > 150 px
    outside_pt = np.array([550.0, 300.0])
    # Brief glance (100 ms) -> stays ACTIVE
    status_brief = controller.update(stabilizer, outside_pt, 1.1)
    assert status_brief.state == MagnifierState.ACTIVE

    # Sustained outside for > 300 ms (t=1.45s - 1.1s = 350 ms) -> resets to IDLE
    status_escaped = controller.update(stabilizer, outside_pt, 1.45)
    assert status_escaped.state == MagnifierState.IDLE
    assert controller.state == MagnifierState.IDLE


def test_magnifier_dismiss_and_reset():
    settings = MagnifierSettings(enabled=True)
    controller = MagnifierController(settings)

    controller.center = np.array([200.0, 200.0])
    controller.state = MagnifierState.ACTIVE

    controller.dismiss()
    assert controller.state == MagnifierState.IDLE
    assert controller.center is None


def test_magnifier_aim_dwell_fired_click():
    settings = MagnifierSettings(
        enabled=True,
        trigger_mode="dwell",
        trigger_dwell_s=1.0,
        aim_dwell_s=0.7,
        lens_radius_px=160,
    )
    controller = MagnifierController(settings)
    stabilizer = FixationStabilizer(radius_px=45.0)

    center = np.array([500.0, 500.0])

    # 1. Ativa a lupa em t=1.0s
    stabilizer(center, 0.0)
    status_act = controller.update(stabilizer, center, 1.0)
    assert status_act.state == MagnifierState.ACTIVE
    assert status_act.aim_progress == pytest.approx(0.0)
    assert not status_act.fired_click

    # 2. Metade do aim dwell (t=1.35s -> 0.35s após ativação)
    status_half = controller.update(stabilizer, center, 1.35)
    assert status_half.state == MagnifierState.ACTIVE
    assert status_half.aim_progress == pytest.approx(0.5, abs=0.05)
    assert not status_half.fired_click

    # 3. Completa o aim dwell (t=1.70s -> 0.70s após ativação)
    status_click = controller.update(stabilizer, center, 1.70)
    assert status_click.state == MagnifierState.ACTIVE
    assert status_click.aim_progress == pytest.approx(1.0)
    assert status_click.fired_click

    # 4. Próximo frame (t=1.75s): não repete o disparo
    status_next = controller.update(stabilizer, center, 1.75)
    assert not status_next.fired_click


def test_magnifier_corner_clamping_exact_mapping():
    settings = MagnifierSettings(
        enabled=True,
        trigger_mode="dwell",
        trigger_dwell_s=0.5,
        zoom_factor=2.0,
        lens_radius_px=160,
    )
    controller = MagnifierController(settings, screen_size=(1920, 1080))
    stabilizer = FixationStabilizer(radius_px=45.0)

    # Ponto no canto superior esquerdo (20, 20)
    corner = np.array([20.0, 20.0])
    stabilizer(corner, 0.0)
    status = controller.update(stabilizer, corner, 0.6)

    assert status.state == MagnifierState.ACTIVE
    # A janela 320x320 deve ser clampeada na borda (0, 0)
    assert controller.window_pos == (0, 0)
    assert controller.roi_center is not None

    # Mira na posição (160, 160) da tela (que é exatamente o centro da janela da lente)
    gaze_center_lens = np.array([160.0, 160.0])
    target = controller.map_to_real_screen(gaze_center_lens)
    # Deve mapear exatamente para roi_center
    assert target[0] == pytest.approx(controller.roi_center[0])
    assert target[1] == pytest.approx(controller.roi_center[1])


def test_magnifier_wide_saccade_instant_escape():
    settings = MagnifierSettings(
        enabled=True,
        trigger_mode="dwell",
        trigger_dwell_s=0.5,
        lens_radius_px=100,
        escape_margin_px=50.0,  # escape radius = 150 px; 2.5x = 375 px
        wide_saccade_confirm_frames=1,
    )
    controller = MagnifierController(settings)
    stabilizer = FixationStabilizer(radius_px=45.0)

    center = np.array([500.0, 500.0])
    stabilizer(center, 0.0)
    controller.update(stabilizer, center, 0.6)
    assert controller.state == MagnifierState.ACTIVE

    # Sacada ampla instantânea para (900, 500), dist = 400 px > 375 px
    saccade_pt = np.array([900.0, 500.0])
    status = controller.update(stabilizer, saccade_pt, 0.65)
    # Deve fechar imediatamente no primeiríssimo frame sem aguardar 250 ms
    assert status.state == MagnifierState.IDLE
    assert controller.state == MagnifierState.IDLE


def _make_linear_mapper(screen_size: tuple[int, int] = (1920, 1080)):
    from lorena.mapping.gaze_mapper import GazeMapper

    mapper = GazeMapper(degree=1, screen_size=screen_size)
    mapper._mu = np.array([0.5, 0.0])
    mapper._sigma = np.array([0.1, 0.1])
    mapper._beta = np.array([[screen_size[0] / 2.0, screen_size[1] / 2.0], [400.0, 0.0], [0.0, 400.0]])
    mapper._zmin = np.array([-2.0, -2.0])
    mapper._zmax = np.array([2.0, 2.0])
    return mapper


@pytest.mark.unit
def test_magnifier_aim_dwell_resets_while_moving_inside_lens():
    settings = MagnifierSettings(
        enabled=True,
        trigger_mode="dwell",
        trigger_dwell_s=0.5,
        charge_dwell_s=0.3,
        aim_dwell_s=0.7,
        lens_radius_px=160,
        escape_margin_px=70.0,
    )
    controller = MagnifierController(settings)
    stabilizer = FixationStabilizer(radius_px=45.0)

    center = np.array([500.0, 500.0])
    stabilizer(center, 0.0)
    assert controller.update(stabilizer, center, 0.5).state == MagnifierState.ACTIVE

    # Move dentro da lente além de aim_radius (60 px > 45 px) a cada 0.3s por 2.1s
    t = 0.5
    positions = [np.array([560.0, 500.0]), np.array([500.0, 500.0])]
    for i in range(7):
        t += 0.3
        status = controller.update(stabilizer, positions[i % 2], t)
        assert status.state == MagnifierState.ACTIVE
        assert not status.fired_click
        assert status.aim_progress < 1.0

    # Ao estabilizar na última posição por 0.7s, progride e dispara exatamente uma vez
    last_pos = positions[6 % 2]
    half = controller.update(stabilizer, last_pos, t + 0.35)
    assert half.aim_progress == pytest.approx(0.5, abs=0.05)
    assert not half.fired_click

    fired = controller.update(stabilizer, last_pos, t + 0.70)
    assert fired.aim_progress == pytest.approx(1.0)
    assert fired.fired_click


@pytest.mark.unit
def test_magnifier_aim_dwell_resets_during_escape_grace_period():
    settings = MagnifierSettings(
        enabled=True,
        trigger_mode="dwell",
        trigger_dwell_s=0.5,
        charge_dwell_s=0.3,
        aim_dwell_s=0.7,
        lens_radius_px=100,
        escape_margin_px=50.0,  # escape_radius = 150 px
        escape_hold_s=0.25,
    )
    controller = MagnifierController(settings)
    stabilizer = FixationStabilizer(radius_px=45.0)

    center = np.array([500.0, 500.0])
    stabilizer(center, 0.0)
    controller.update(stabilizer, center, 0.5)

    charging = controller.update(stabilizer, center, 1.06)
    assert charging.aim_progress == pytest.approx(0.8, abs=0.02)
    assert not charging.fired_click

    # Sai da lente por 200 ms (< 250 ms grace), mesmo já passando de 0.7s totais
    outside_pt = np.array([700.0, 500.0])
    grace = controller.update(stabilizer, outside_pt, 1.26)
    assert grace.state == MagnifierState.ACTIVE
    assert grace.aim_progress == pytest.approx(0.0)
    assert not grace.fired_click

    # Ao retornar para a lente, a mira recomeça do zero
    returned = controller.update(stabilizer, center, 1.30)
    assert returned.state == MagnifierState.ACTIVE
    assert returned.aim_progress == pytest.approx(0.0)
    assert not returned.fired_click


@pytest.mark.unit
@pytest.mark.parametrize(
    "mode,allow_aim_click",
    [
        ("zoom_and_click", False),
        ("inspect", True),
    ],
    ids=["allow_aim_click_false", "inspect_mode"],
)
def test_magnifier_respects_allow_aim_click_and_inspect_mode(mode: str, allow_aim_click: bool):
    settings = MagnifierSettings(
        enabled=True,
        trigger_mode="dwell",
        trigger_dwell_s=0.5,
        charge_dwell_s=0.3,
        aim_dwell_s=0.7,
        mode=mode,
    )
    controller = MagnifierController(settings)
    stabilizer = FixationStabilizer(radius_px=45.0)

    center = np.array([500.0, 500.0])
    stabilizer(center, 0.0)
    status_open = controller.update(stabilizer, center, 0.5, allow_aim_click=allow_aim_click)
    assert status_open.state == MagnifierState.ACTIVE
    assert status_open.aim_progress == pytest.approx(0.0)
    assert not status_open.fired_click

    for step in range(1, 21):
        status = controller.update(stabilizer, center, 0.5 + step * 0.1, allow_aim_click=allow_aim_click)
        assert status.state == MagnifierState.ACTIVE
        assert status.aim_progress == pytest.approx(0.0)
        assert not status.fired_click


@pytest.mark.unit
def test_magnifier_no_reopen_loop_after_dismiss_on_same_fixation():
    settings = MagnifierSettings(enabled=True, trigger_mode="dwell", trigger_dwell_s=1.0, charge_dwell_s=0.7)
    controller = MagnifierController(settings)
    stabilizer = FixationStabilizer(radius_px=45.0)

    center = np.array([500.0, 500.0])
    stabilizer(center, 0.0)
    assert controller.update(stabilizer, center, 1.0).state == MagnifierState.ACTIVE

    controller.dismiss(stabilizer.fixation_start)
    for i in range(1, 61):
        status = controller.update(stabilizer, center, 1.0 + i * (1.0 / 30.0))
        assert status.state == MagnifierState.IDLE

    # Nova fixação distinta volta a abrir normalmente
    new_center = np.array([800.0, 500.0])
    stabilizer(new_center, 3.1)
    assert controller.update(stabilizer, new_center, 4.15).state == MagnifierState.ACTIVE


@pytest.mark.unit
def test_magnifier_no_reopen_loop_after_escape_on_same_fixation():
    settings = MagnifierSettings(
        enabled=True,
        trigger_mode="dwell",
        trigger_dwell_s=0.5,
        charge_dwell_s=0.3,
        lens_radius_px=100,
        escape_margin_px=50.0,
        escape_hold_s=0.25,
        wide_saccade_confirm_frames=1,
    )
    controller = MagnifierController(settings)
    stabilizer = FixationStabilizer(radius_px=45.0)

    # Caso 1: escape após 250 ms fora da lente
    center = np.array([500.0, 500.0])
    stabilizer(center, 0.0)
    assert controller.update(stabilizer, center, 0.5).state == MagnifierState.ACTIVE

    outside = np.array([700.0, 500.0])
    assert controller.update(stabilizer, outside, 0.6).state == MagnifierState.ACTIVE
    assert controller.update(stabilizer, outside, 0.9).state == MagnifierState.IDLE

    for i in range(1, 31):
        assert controller.update(stabilizer, center, 0.9 + i * 0.05).state == MagnifierState.IDLE

    # Caso 2: escape imediato por sacada ampla
    new_center = np.array([900.0, 500.0])
    stabilizer(new_center, 3.0)
    assert controller.update(stabilizer, new_center, 3.55).state == MagnifierState.ACTIVE

    far = np.array([1500.0, 500.0])
    assert controller.update(stabilizer, far, 3.60).state == MagnifierState.IDLE
    for i in range(1, 31):
        assert controller.update(stabilizer, new_center, 3.60 + i * 0.05).state == MagnifierState.IDLE


@pytest.mark.integration
def test_cursor_session_dwell_mode_no_infinite_click_or_reopen_loop(mock_cursor):
    from lorena.config import Settings
    from lorena.domain.models import GazeFeatures
    from lorena.services.cursor_session import CursorSession, SessionContext

    settings = Settings()
    settings.tracking.click_mode = "dwell"
    settings.tracking.dwell_s = 1.2
    settings.magnifier.enabled = True
    settings.magnifier.trigger_mode = "dwell"
    settings.magnifier.mode = "zoom_and_click"
    settings.magnifier.charge_dwell_s = 0.7
    settings.magnifier.trigger_dwell_s = 1.0
    settings.magnifier.aim_dwell_s = 0.7

    session = CursorSession(_make_linear_mapper(), mock_cursor, settings)
    dt = 1.0 / 30.0
    opened = False
    reopened_after_click = False
    clicked = False

    for i in range(150):
        t = i * dt
        feat = GazeFeatures(t, 0.5, 0.0, 0.0, 0.0, 0.3, 0.3, 1.0, 1.0, 1.0)
        status = session.on_frame(feat, t)
        mag = status.magnifier
        if mag is not None and mag.state is MagnifierState.ACTIVE:
            if clicked:
                reopened_after_click = True
            opened = True
        if len(mock_cursor.clicks) > 0:
            clicked = True

    assert opened
    assert len(mock_cursor.clicks) == 1
    assert not reopened_after_click


@pytest.mark.integration
def test_cursor_session_wink_mode_no_aim_dwell_and_no_reopen_after_wink(mock_cursor):
    from lorena.config import Settings
    from lorena.domain.models import GazeFeatures
    from lorena.services.cursor_session import CursorSession, SessionContext

    settings = Settings()
    settings.tracking.click_mode = "wink"
    settings.magnifier.enabled = True
    settings.magnifier.trigger_mode = "dwell"
    settings.magnifier.mode = "zoom_and_click"
    settings.magnifier.charge_dwell_s = 0.7
    settings.magnifier.trigger_dwell_s = 1.0
    settings.magnifier.aim_dwell_s = 0.7

    session = CursorSession(_make_linear_mapper(), mock_cursor, settings)
    dt = 1.0 / 30.0
    t = 0.0

    # 2.5s olhando fixo sem piscar: lupa abre, aim_progress permanece 0 e zero cliques
    active_seen = False
    for _ in range(75):
        feat = GazeFeatures(t, 0.5, 0.0, 0.0, 0.0, 0.3, 0.3, 1.0, 1.0, 1.0)
        status = session.on_frame(feat, t)
        if status.magnifier is not None and status.magnifier.state is MagnifierState.ACTIVE:
            active_seen = True
            assert status.magnifier.aim_progress == pytest.approx(0.0)
        t += dt

    assert active_seen
    assert mock_cursor.clicks == []

    # Piscada esquerda válida (~0.35s): lupa deve permanecer ACTIVE durante freeze
    saw_freeze_with_active_lens = False
    for _ in range(11):
        feat = GazeFeatures(t, 0.5, 0.0, 0.0, 0.0, 0.05, 0.3, 0.0, 1.0, 1.0)
        status = session.on_frame(feat, t)
        if session._blink.freeze:
            saw_freeze_with_active_lens = (
                status.magnifier is not None and status.magnifier.state is MagnifierState.ACTIVE
            )
        t += dt

    assert saw_freeze_with_active_lens

    # Reabre olho esquerdo: dispara exatamente 1 clique e fecha a lupa na mesma frame
    reopen_feat = GazeFeatures(t, 0.5, 0.0, 0.0, 0.0, 0.3, 0.3, 1.0, 1.0, 1.0)
    click_status = session.on_frame(reopen_feat, t)
    assert mock_cursor.clicks == ["left"]
    assert click_status.magnifier is not None
    assert click_status.magnifier.state is MagnifierState.IDLE
    t += dt

    # 60 frames seguintes na mesma fixação: sem segundo clique e sem reabertura
    for _ in range(60):
        feat = GazeFeatures(t, 0.5, 0.0, 0.0, 0.0, 0.3, 0.3, 1.0, 1.0, 1.0)
        status = session.on_frame(feat, t)
        assert status.magnifier is not None
        assert status.magnifier.state is MagnifierState.IDLE
        t += dt

    assert mock_cursor.clicks == ["left"]


@pytest.mark.integration
def test_cursor_session_inspect_mode_never_fires_clicks(mock_cursor):
    from lorena.config import Settings
    from lorena.domain.models import GazeFeatures
    from lorena.services.cursor_session import CursorSession, SessionContext

    settings = Settings()
    settings.tracking.click_mode = "dwell"
    settings.tracking.dwell_s = 1.2
    settings.magnifier.enabled = True
    settings.magnifier.trigger_mode = "dwell"
    settings.magnifier.mode = "inspect"
    settings.magnifier.charge_dwell_s = 0.7
    settings.magnifier.trigger_dwell_s = 1.0
    settings.magnifier.aim_dwell_s = 0.7

    session = CursorSession(_make_linear_mapper(), mock_cursor, settings)
    dt = 1.0 / 30.0
    active_seen = False

    for i in range(90):
        t = i * dt
        feat = GazeFeatures(t, 0.5, 0.0, 0.0, 0.0, 0.3, 0.3, 1.0, 1.0, 1.0)
        status = session.on_frame(feat, t)
        if status.magnifier is not None and status.magnifier.state is MagnifierState.ACTIVE:
            active_seen = True
            assert status.magnifier.aim_progress == pytest.approx(0.0)

    assert active_seen
    assert mock_cursor.clicks == []


@pytest.mark.unit
def test_magnifier_default_wink_other_never_auto_opens_on_dwell():
    settings = MagnifierSettings()
    assert settings.trigger_mode == "wink_other"
    controller = MagnifierController(settings)
    stabilizer = FixationStabilizer(radius_px=45.0)

    center = np.array([600.0, 400.0])
    stabilizer(center, 0.0)
    for step in range(1, 91):
        status = controller.update(stabilizer, center, step * (1.0 / 30.0))
        assert status.state is MagnifierState.IDLE


@pytest.mark.unit
def test_magnifier_toggle_opens_wide_roi_and_closes():
    settings = MagnifierSettings(lens_radius_px=220, zoom_factor=2.0)
    controller = MagnifierController(settings, screen_size=(1920, 1080))
    anchor = np.array([960.0, 540.0])

    opened = controller.toggle(anchor, 1.0, fixation_start=0.5)
    assert opened.state is MagnifierState.ACTIVE
    assert controller.roi_rect == (850, 430, 1070, 650)
    assert opened.lens_radius_px == 220

    closed = controller.toggle(anchor, 1.5, fixation_start=0.5)
    assert closed.state is MagnifierState.IDLE
    assert controller.roi_rect is None


@pytest.mark.unit
def test_magnifier_wide_saccade_requires_confirm_frames():
    settings = MagnifierSettings(
        lens_radius_px=200,
        escape_margin_px=100.0,  # escape=300; 2.5x=750
        wide_saccade_confirm_frames=3,
        escape_hold_s=0.85,
    )
    controller = MagnifierController(settings, screen_size=(1920, 1080))
    stabilizer = FixationStabilizer(radius_px=45.0)
    center = np.array([500.0, 500.0])
    stabilizer(center, 0.0)
    controller.open_at(center, 0.1, fixation_start=0.0)

    spike = np.array([1500.0, 500.0])  # dist=1000 > 750
    assert controller.update(stabilizer, spike, 0.15).state is MagnifierState.ACTIVE
    assert controller.update(stabilizer, spike, 0.18).state is MagnifierState.ACTIVE
    assert controller.update(stabilizer, center, 0.21).state is MagnifierState.ACTIVE

    assert controller.update(stabilizer, spike, 0.24).state is MagnifierState.ACTIVE
    assert controller.update(stabilizer, spike, 0.27).state is MagnifierState.ACTIVE
    assert controller.update(stabilizer, spike, 0.30).state is MagnifierState.IDLE


@pytest.mark.unit
def test_magnifier_escape_hold_duration_persists_through_short_glance():
    settings = MagnifierSettings(
        lens_radius_px=200,
        escape_margin_px=100.0,
        escape_hold_s=0.85,
        wide_saccade_confirm_frames=3,
    )
    controller = MagnifierController(settings, screen_size=(1920, 1080))
    stabilizer = FixationStabilizer(radius_px=45.0)
    center = np.array([500.0, 500.0])
    stabilizer(center, 0.0)
    controller.open_at(center, 0.0, fixation_start=0.0)

    outside = np.array([900.0, 500.0])  # dist=400 > 300, < 750
    assert controller.update(stabilizer, outside, 0.10).state is MagnifierState.ACTIVE
    assert controller.update(stabilizer, outside, 0.50).state is MagnifierState.ACTIVE
    assert controller.update(stabilizer, outside, 0.96).state is MagnifierState.IDLE


@pytest.mark.unit
def test_magnifier_semantic_snap_prefers_nested_smallest_and_respects_radius():
    from lorena.domain.models import UITarget

    settings = MagnifierSettings(lens_radius_px=220, zoom_factor=2.0, semantic_snap=True, snap_radius_px=42.0)
    controller = MagnifierController(settings, screen_size=(1920, 1080))
    controller.open_at(np.array([960.0, 540.0]), 0.0, fixation_start=0.0)

    outer = UITarget(left=900, top=500, right=1060, bottom=580, name="Container", control_type="listitem")
    inner = UITarget(left=950, top=525, right=990, bottom=555, name="Salvar", control_type="button")
    nearby = UITarget(left=1010, top=600, right=1040, bottom=630, name="Fechar", control_type="button")
    controller.set_targets((outer, inner, nearby))

    # Dentro dos dois alvos aninhados -> escolhe o menor ("Salvar")
    pos_nested, snapped_nested = controller.resolve_target(np.array([980.0, 540.0]))
    assert snapped_nested == inner
    assert pos_nested[0] == pytest.approx(970.0)
    assert pos_nested[1] == pytest.approx(540.0)

    # Fora de "Fechar" mas dentro do raio magnético (distância 20 px <= 42 px) -> gruda em "Fechar"
    pos_near, snapped_near = controller.resolve_target(np.array([1130.0, 720.0]))  # real=(1045, 630)
    assert snapped_near == nearby
    assert pos_near[0] == pytest.approx(1025.0)
    assert pos_near[1] == pytest.approx(615.0)

    # Muito longe dos alvos -> mantém mira livre
    pos_free, snapped_free = controller.resolve_target(np.array([760.0, 340.0]))  # real=(860, 440)
    assert snapped_free is None
    assert pos_free[0] == pytest.approx(860.0)
    assert pos_free[1] == pytest.approx(440.0)


@pytest.mark.integration
def test_cursor_session_toggle_magnifier_transient_none_hover_and_snap_click(mock_cursor):
    import threading

    from lorena.config import Settings
    from lorena.domain.models import GazeFeatures, UITarget
    from lorena.services.cursor_session import CursorSession, SessionContext

    target_ready = threading.Event()
    expected_button = UITarget(left=980, top=520, right=1020, bottom=560, name="Enviar", control_type="button")

    class _FakeProvider:
        def query_roi(self, rect):
            del rect
            target_ready.set()
            return (expected_button,)

    settings = Settings()
    settings.tracking.click_mode = "wink"
    settings.tracking.lost_after_s = 0.5
    settings.blink.click_eye = "left"
    settings.blink.other_eye_magnifier = True
    settings.magnifier.trigger_mode = "wink_other"
    settings.magnifier.semantic_snap = True
    settings.magnifier.snap_radius_px = 42.0

    session = CursorSession(
        _make_linear_mapper(),
        mock_cursor,
        settings,
        SessionContext(target_provider=_FakeProvider()),
    )
    try:
        t = 0.0
        dt = 0.033
        for _ in range(5):
            feat = GazeFeatures(t, 0.5, 0.0, 0.0, 0.0, 0.3, 0.3, 1.0, 1.0, 1.0, ear_norm_left=1.0, ear_norm_right=1.0)
            session.on_frame(feat, t)
            t += dt

        # Pisca olho direito -> abre Lupa sem disparar clique do mouse
        for _ in range(6):
            feat = GazeFeatures(t, 0.5, 0.0, 0.0, 0.0, 0.3, 0.05, 1.0, 0.0, 1.0, ear_norm_left=0.95, ear_norm_right=0.20)
            session.on_frame(feat, t)
            t += dt
        reopen = GazeFeatures(t, 0.5, 0.0, 0.0, 0.0, 0.3, 0.3, 1.0, 1.0, 1.0, ear_norm_left=1.0, ear_norm_right=1.0)
        opened_status = session.on_frame(reopen, t)
        assert opened_status.magnifier is not None
        assert opened_status.magnifier.state is MagnifierState.ACTIVE
        assert mock_cursor.clicks == []
        t += dt

        assert target_ready.wait(timeout=2.0)

        # Falha transitória de face (< lost_after_s) NÃO fecha a lupa
        lost_short = session.on_frame(None, t)
        assert lost_short.magnifier is not None
        assert lost_short.magnifier.state is MagnifierState.ACTIVE
        t += dt

        # Feature não finita e head-hold também preservam status da lupa aberta
        nan_status = session.on_frame(
            GazeFeatures(t, float("nan"), float("nan"), 0.0, 0.0, 0.3, 0.3, 1.0, 1.0, 0.5, ear_norm_left=1.0, ear_norm_right=1.0),
            t,
        )
        assert nan_status.magnifier is not None
        assert nan_status.magnifier.state is MagnifierState.ACTIVE
        t += dt

        hold_status = session.on_frame(
            GazeFeatures(t, 0.5, 0.0, 0.3, 0.0, 0.3, 0.3, 1.0, 1.0, 1.0, ear_norm_left=1.0, ear_norm_right=1.0),
            t,
        )
        assert hold_status.magnifier is not None
        assert hold_status.magnifier.state is MagnifierState.ACTIVE
        t += dt

        # Olha próximo ao botão "Enviar" (real ~ (960, 540), dist 20 px <= 42 px) -> hover e snap no centro (1000, 540)
        hover_feat = GazeFeatures(t, 0.5, 0.0, 0.0, 0.0, 0.3, 0.3, 1.0, 1.0, 1.0, ear_norm_left=1.0, ear_norm_right=1.0)
        hover_status = session.on_frame(hover_feat, t)
        assert hover_status.magnifier is not None
        assert hover_status.magnifier.snapped_target == expected_button
        assert np.allclose(mock_cursor.pos, [1000.0, 540.0], atol=1.0)
        t += dt

        # Pisca olho esquerdo -> clica no centro exato de "Enviar" e fecha a lupa
        for _ in range(6):
            feat = GazeFeatures(t, 0.5, 0.0, 0.0, 0.0, 0.05, 0.3, 0.0, 1.0, 1.0, ear_norm_left=0.20, ear_norm_right=0.95)
            session.on_frame(feat, t)
            t += dt
        click_status = session.on_frame(
            GazeFeatures(t, 0.5, 0.0, 0.0, 0.0, 0.3, 0.3, 1.0, 1.0, 1.0, ear_norm_left=1.0, ear_norm_right=1.0),
            t,
        )
        assert mock_cursor.clicks == ["left"]
        assert np.allclose(mock_cursor.pos, [1000.0, 540.0], atol=1.0)
        assert click_status.magnifier is not None
        assert click_status.magnifier.state is MagnifierState.IDLE
    finally:
        session.close()


@pytest.mark.integration
def test_cursor_session_other_eye_ignored_outside_wink_other_mode(mock_cursor):
    from lorena.config import Settings
    from lorena.domain.models import GazeFeatures
    from lorena.services.cursor_session import CursorSession

    settings = Settings()
    settings.blink.other_eye_magnifier = True
    settings.magnifier.trigger_mode = "dwell"
    session = CursorSession(_make_linear_mapper(), mock_cursor, settings)
    try:
        t = 0.0
        for _ in range(6):
            feat = GazeFeatures(t, 0.5, 0.0, 0.0, 0.0, 0.3, 0.05, 1.0, 0.0, 1.0, ear_norm_left=0.95, ear_norm_right=0.20)
            session.on_frame(feat, t)
            assert not session._blink.freeze
            t += 0.033
        reopen = session.on_frame(
            GazeFeatures(t, 0.5, 0.0, 0.0, 0.0, 0.3, 0.3, 1.0, 1.0, 1.0, ear_norm_left=1.0, ear_norm_right=1.0),
            t,
        )
        assert reopen.magnifier is None or reopen.magnifier.state is MagnifierState.IDLE
    finally:
        session.close()

