import pytest

from lorena.config import BlinkSettings
from lorena.domain.models import GestureEvent
from lorena.vision.blink_detector import BlinkDetector


def test_natural_bilateral_blink_is_ignored():
    settings = BlinkSettings()
    detector = BlinkDetector(settings)

    # Initial open
    t = 0.0
    assert detector.update(1.0, 1.0, t) is None
    assert not detector.freeze

    # Both eyes close (natural blink)
    t = 0.05
    assert detector.update(0.1, 0.1, t) is None
    assert detector.state == "both"

    # Both eyes reopen at 150ms
    t = 0.15
    event = detector.update(1.0, 1.0, t)
    assert event is None  # Natural blink does NOT click
    assert detector.state == "open"


def test_left_wink_triggers_click():
    settings = BlinkSettings(min_wink_s=0.20, max_click_s=1.00)
    detector = BlinkDetector(settings)

    t = 0.0
    assert detector.update(1.0, 1.0, t) is None

    # Left eye closes, right stays open
    t = 0.10
    assert detector.update(0.15, 0.9, t) is None
    assert detector.state == "wink"
    assert detector.freeze

    # After 300ms, left eye reopens
    t = 0.40
    event = detector.update(0.85, 0.9, t)
    assert event == GestureEvent.CLICK
    assert detector.state == "refractory"

    # Refractory period prevents immediate repeat
    t = 0.50
    assert detector.update(0.15, 0.9, t) is None

    # Reopens after refractory (0.4s later)
    t = 0.85
    assert detector.update(0.9, 0.9, t) is None
    assert detector.state == "open"


def test_long_wink_triggers_right_click():
    settings = BlinkSettings(min_wink_s=0.20, max_click_s=1.00, max_long_wink_s=2.50)
    detector = BlinkDetector(settings)

    t = 0.0
    detector.update(1.0, 1.0, t)

    # Left eye closes
    t = 0.10
    detector.update(0.15, 0.9, t)

    # Reopens after 1.4 seconds (long wink)
    t = 1.50
    event = detector.update(0.9, 0.9, t)
    assert event == GestureEvent.RIGHT_CLICK


def test_both_eyes_hold_toggles_pause():
    settings = BlinkSettings(pause_hold_s=1.20)
    detector = BlinkDetector(settings)

    t = 0.0
    detector.update(1.0, 1.0, t)

    # Both eyes close
    t = 0.10
    detector.update(0.1, 0.1, t)

    # Held closed for 1.5s
    t = 1.60
    event = detector.update(0.9, 0.9, t)
    assert event == GestureEvent.TOGGLE_PAUSE


@pytest.mark.unit
def test_left_wink_looking_down_with_unclipped_ear_norm():
    settings = BlinkSettings(click_eye="left")
    detector = BlinkDetector(settings)

    # Olhos abertos olhando para baixo
    assert detector.update(0.8, 0.9, 0.0, ear_norm=(0.85, 0.95)) is None
    assert detector.state == "open"

    # Cenário empírico left_down: ambos openness=0.0, mas razão EAR_R/EAR_L = 0.336/0.195 = 1.72 >= 1.35
    for step in range(8):
        t = 0.10 + step * 0.04
        ev = detector.update(0.0, 0.0, t, ear_norm=(0.195, 0.336))
        assert ev is None
        assert detector.state == "wink"

    # Reabertura após 320 ms (>= min_wink_s=0.15) dispara CLICK
    event = detector.update(0.8, 0.9, 0.42, ear_norm=(0.85, 0.95))
    assert event == GestureEvent.CLICK
    assert detector.state == "refractory"


@pytest.mark.unit
def test_wink_survives_transient_contralateral_dip_and_rejects_sustained_both():
    settings = BlinkSettings(click_eye="left", both_confirm_frames=3)
    detector = BlinkDetector(settings)

    detector.update(1.0, 1.0, 0.0, ear_norm=(1.0, 1.0))
    # Entra em wink assimétrico
    detector.update(0.0, 0.7, 0.10, ear_norm=(0.20, 0.70))
    assert detector.state == "wink"

    # 2 frames transitórios sem assimetria não derrubam wink -> both
    detector.update(0.0, 0.0, 0.14, ear_norm=(0.20, 0.22))
    detector.update(0.0, 0.0, 0.18, ear_norm=(0.20, 0.22))
    assert detector.state == "wink"

    # Recupera assimetria -> zera streak e clica ao reabrir
    detector.update(0.0, 0.7, 0.22, ear_norm=(0.20, 0.70))
    assert detector.state == "wink"
    assert detector.update(1.0, 1.0, 0.30, ear_norm=(0.95, 0.95)) == GestureEvent.CLICK

    # Agora testa 3 frames consecutivos sem assimetria -> converte para BOTH e cancela clique
    detector.update(1.0, 1.0, 0.60, ear_norm=(1.0, 1.0))
    assert detector.state == "open"
    detector.update(0.0, 0.7, 0.70, ear_norm=(0.20, 0.70))
    assert detector.state == "wink"
    detector.update(0.0, 0.0, 0.74, ear_norm=(0.20, 0.22))
    detector.update(0.0, 0.0, 0.78, ear_norm=(0.20, 0.22))
    detector.update(0.0, 0.0, 0.82, ear_norm=(0.20, 0.22))
    assert detector.state == "both"
    assert detector.update(1.0, 1.0, 0.90, ear_norm=(0.95, 0.95)) is None
    assert detector.state == "open"


@pytest.mark.unit
def test_consecutive_rapid_winks_not_swallowed_by_refractory():
    settings = BlinkSettings(click_eye="left", min_wink_s=0.15, refractory_s=0.15)
    detector = BlinkDetector(settings)

    detector.update(1.0, 1.0, 0.0, ear_norm=(1.0, 1.0))
    # Primeiro wink (0.10 -> 0.40)
    detector.update(0.0, 0.8, 0.10, ear_norm=(0.25, 0.80))
    assert detector.update(1.0, 1.0, 0.40, ear_norm=(0.95, 0.95)) == GestureEvent.CLICK
    assert detector.state == "refractory"

    # Abertura após 220 ms (antes era engolido por refractory_s=0.40)
    assert detector.update(1.0, 1.0, 0.62, ear_norm=(0.95, 0.95)) is None
    assert detector.state == "open"

    # Segundo wink consecutivo dispara segundo CLICK
    detector.update(0.0, 0.8, 0.66, ear_norm=(0.25, 0.80))
    assert detector.state == "wink"
    assert detector.update(1.0, 1.0, 0.96, ear_norm=(0.95, 0.95)) == GestureEvent.CLICK


@pytest.mark.unit
def test_looking_down_natural_bilateral_blink_is_ignored():
    settings = BlinkSettings(click_eye="left")
    detector = BlinkDetector(settings)

    detector.update(0.8, 0.8, 0.0, ear_norm=(0.85, 0.85))
    # Piscada natural olhando para baixo: razão 0.17/0.16 = 1.06 < 1.35 -> BOTH
    detector.update(0.0, 0.0, 0.10, ear_norm=(0.16, 0.17))
    assert detector.state == "both"
    detector.update(0.0, 0.0, 0.20, ear_norm=(0.16, 0.17))
    assert detector.update(0.8, 0.8, 0.30, ear_norm=(0.85, 0.85)) is None
    assert detector.state == "open"


@pytest.mark.unit
@pytest.mark.parametrize("click_eye", ["left", "right"], ids=["left-eye", "right-eye"])
def test_wink_symmetry_for_left_and_right_click_eye(click_eye: str):
    settings = BlinkSettings(click_eye=click_eye)
    detector = BlinkDetector(settings)

    detector.update(1.0, 1.0, 0.0, ear_norm=(1.0, 1.0))
    if click_eye == "left":
        ev_close = detector.update(0.0, 0.0, 0.10, ear_norm=(0.195, 0.336))
    else:
        ev_close = detector.update(0.0, 0.0, 0.10, ear_norm=(0.336, 0.195))
    assert ev_close is None
    assert detector.state == "wink"

    assert detector.update(1.0, 1.0, 0.35, ear_norm=(0.95, 0.95)) == GestureEvent.CLICK


@pytest.mark.integration
def test_cursor_session_wink_looking_down_integration(mock_cursor):
    import numpy as np

    from lorena.config import Settings
    from lorena.domain.models import EyeObservation, FaceObservation
    from lorena.mapping.gaze_mapper import GazeMapper
    from lorena.services.cursor_session import CursorSession
    from lorena.vision.gaze_features import GazeFeatureExtractor, OpennessModel

    settings = Settings()
    settings.tracking.click_mode = "wink"
    settings.blink.click_eye = "left"

    mapper = GazeMapper(degree=1, screen_size=(1920, 1080))
    mapper._mu = np.array([0.5, 0.0])
    mapper._sigma = np.array([0.1, 0.1])
    mapper._beta = np.array([[960.0, 540.0], [400.0, 0.0], [0.0, 400.0]])
    mapper._zmin = np.array([-2.0, -2.0])
    mapper._zmax = np.array([2.0, 2.0])

    extractor = GazeFeatureExtractor(OpennessModel(settings.blink, open_left=0.2772, open_right=0.2590))
    session = CursorSession(mapper, mock_cursor, settings)

    def make_face(t: float, ear_l: float, ear_r: float) -> FaceObservation:
        left_eye = EyeObservation(
            iris=np.array([120.0, 100.0]),
            start_corner=np.array([100.0, 100.0]),
            end_corner=np.array([140.0, 100.0]),
            ear=ear_l,
        )
        right_eye = EyeObservation(
            iris=np.array([220.0, 100.0]),
            start_corner=np.array([200.0, 100.0]),
            end_corner=np.array([240.0, 100.0]),
            ear=ear_r,
        )
        return FaceObservation(timestamp=t, left_eye=left_eye, right_eye=right_eye)

    # Olhos abertos olhando para baixo
    for t in (0.0, 0.033):
        session.on_frame(extractor.extract(make_face(t, 0.24, 0.25)), t)

    # Wink esquerdo olhando para baixo (openness=0.0/0.0, ear_l=0.054, ear_r=0.087)
    for step in range(8):
        t = 0.10 + step * 0.035
        session.on_frame(extractor.extract(make_face(t, 0.054, 0.087)), t)

    # Reabre: deve disparar exatamente 1 clique esquerdo
    status = session.on_frame(extractor.extract(make_face(0.42, 0.24, 0.25)), 0.42)
    assert status.last_event == GestureEvent.CLICK
    assert mock_cursor.clicks == ["left"]


@pytest.mark.unit
@pytest.mark.parametrize("click_eye", ["left", "right"], ids=["click-left-toggle-right", "click-right-toggle-left"])
def test_other_eye_wink_triggers_toggle_magnifier(click_eye: str):
    settings = BlinkSettings(click_eye=click_eye, other_eye_magnifier=True)
    detector = BlinkDetector(settings)

    detector.update(1.0, 1.0, 0.0, ear_norm=(1.0, 1.0))
    if click_eye == "left":
        ev = detector.update(1.0, 0.0, 0.10, ear_norm=(0.95, 0.20))
    else:
        ev = detector.update(0.0, 1.0, 0.10, ear_norm=(0.20, 0.95))
    assert ev is None
    assert detector.state == "other_wink"
    assert detector.freeze

    assert detector.update(1.0, 1.0, 0.35, ear_norm=(1.0, 1.0)) == GestureEvent.TOGGLE_MAGNIFIER
    assert detector.state == "refractory"


@pytest.mark.unit
def test_other_eye_wink_disabled_when_flag_false():
    settings = BlinkSettings(click_eye="left", other_eye_magnifier=False)
    detector = BlinkDetector(settings)

    detector.update(1.0, 1.0, 0.0, ear_norm=(1.0, 1.0))
    detector.update(1.0, 0.0, 0.10, ear_norm=(0.95, 0.20))
    assert detector.state == "open"
    assert detector.update(1.0, 1.0, 0.35, ear_norm=(1.0, 1.0)) is None


@pytest.mark.unit
def test_other_eye_wink_downgrades_to_both_on_bilateral_blink():
    settings = BlinkSettings(click_eye="left", other_eye_magnifier=True, both_confirm_frames=3)
    detector = BlinkDetector(settings)

    detector.update(1.0, 1.0, 0.0, ear_norm=(1.0, 1.0))
    detector.update(1.0, 0.0, 0.10, ear_norm=(0.95, 0.20))
    assert detector.state == "other_wink"

    for step in range(3):
        detector.update(0.0, 0.0, 0.14 + step * 0.03, ear_norm=(0.21, 0.20))
    assert detector.state == "both"
    assert detector.update(1.0, 1.0, 0.35, ear_norm=(1.0, 1.0)) is None
