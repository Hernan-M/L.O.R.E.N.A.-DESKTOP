"""Detector de gestos de piscada (wink) com histerese e janelas de tempo.

Corrige os problemas do ``is_left_blinking`` antigo:
* não depende de achar a pupila (usa EAR normalizado);
* piscadas naturais (os dois olhos) são ignoradas;
* exige duração mínima (ruído de 1 frame não clica);
* período refratário (um gesto = um clique);
* expõe ``freeze`` para congelar o cursor enquanto a pálpebra fecha.

Estados::

    OPEN → WINK (olho de clique fecha, outro aberto) → CLICK/RIGHT_CLICK → REFRACTORY
    OPEN → BOTH (ambos fecham) → OPEN (piscada natural) | TOGGLE_PAUSE (longa)
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from lorena.config import BlinkSettings
from lorena.domain.models import GestureEvent


class _State(Enum):
    OPEN = "open"
    WINK = "wink"
    OTHER_WINK = "other_wink"
    BOTH = "both"
    REFRACTORY = "refractory"


@dataclass(frozen=True, slots=True)
class _EyeSignal:
    click_closed: bool
    click_open: bool
    other_closed: bool
    other_open: bool
    click_asymmetry: float
    other_asymmetry: float


class BlinkDetector:
    def __init__(self, settings: BlinkSettings) -> None:
        self._s = settings
        self._state = _State.OPEN
        self._t0 = 0.0
        self._both_streak = 0

    @property
    def state(self) -> str:
        return self._state.value

    @property
    def freeze(self) -> bool:
        """Verdadeiro enquanto um gesto está em andamento (cursor deve ficar parado)."""
        return self._state in (_State.WINK, _State.OTHER_WINK, _State.BOTH)

    def reset(self) -> None:
        self._state = _State.OPEN
        self._both_streak = 0

    def _select_signal(
        self,
        openness_left: float,
        openness_right: float,
        ear_norm: tuple[float, float] | None,
    ) -> _EyeSignal:
        s = self._s
        if ear_norm is not None:
            left_val, right_val = ear_norm
            close_th, reopen_th = s.ear_close_ratio, s.ear_reopen_ratio
        else:
            left_val, right_val = openness_left, openness_right
            close_th, reopen_th = s.close_threshold, s.reopen_threshold
        click, other = (left_val, right_val) if s.click_eye == "left" else (right_val, left_val)
        return _EyeSignal(
            click_closed=click < close_th,
            click_open=click > reopen_th,
            other_closed=other < close_th,
            other_open=other > reopen_th,
            click_asymmetry=other / max(click, s.asymmetry_floor),
            other_asymmetry=click / max(other, s.asymmetry_floor),
        )

    def _handle_open(self, sig: _EyeSignal, t: float) -> None:
        s = self._s
        if sig.click_closed and sig.click_asymmetry >= s.asymmetry_ratio:
            self._enter(_State.WINK, t)
        elif s.other_eye_magnifier and sig.other_closed and sig.other_asymmetry >= s.asymmetry_ratio:
            self._enter(_State.OTHER_WINK, t)
        elif sig.click_closed and sig.other_closed:
            self._enter(_State.BOTH, t)

    def _check_bilateral_downgrade(self, other_closed: bool, asymmetry: float) -> bool:
        if other_closed and asymmetry < self._s.asymmetry_ratio:
            self._both_streak += 1
            if self._both_streak >= max(1, self._s.both_confirm_frames):
                self._state = _State.BOTH  # mantém t0 para detecção de pause hold
                self._both_streak = 0
                return True
        else:
            self._both_streak = 0
        return False

    def _handle_wink(self, sig: _EyeSignal, t: float) -> GestureEvent | None:
        if self._check_bilateral_downgrade(sig.other_closed, sig.click_asymmetry):
            return None
        if not sig.click_open:
            return None
        s = self._s
        duration = t - self._t0
        if duration < s.min_wink_s:
            self._enter(_State.OPEN, t)
            return None
        if duration <= s.max_click_s:
            return self._fire(GestureEvent.CLICK, t)
        if duration <= s.max_long_wink_s:
            return self._fire(GestureEvent.RIGHT_CLICK, t)
        self._enter(_State.OPEN, t)
        return None

    def _handle_other_wink(self, sig: _EyeSignal, t: float) -> GestureEvent | None:
        if self._check_bilateral_downgrade(sig.click_closed, sig.other_asymmetry):
            return None
        if not sig.other_open:
            return None
        s = self._s
        duration = t - self._t0
        if s.min_wink_s <= duration <= s.max_click_s:
            return self._fire(GestureEvent.TOGGLE_MAGNIFIER, t)
        self._enter(_State.OPEN, t)
        return None

    def _handle_both(self, sig: _EyeSignal, t: float) -> GestureEvent | None:
        if sig.click_open and sig.other_open:
            if t - self._t0 >= self._s.pause_hold_s:
                return self._fire(GestureEvent.TOGGLE_PAUSE, t)
            self._enter(_State.OPEN, t)
        return None

    def _handle_refractory(self, sig: _EyeSignal, t: float) -> None:
        if t - self._t0 >= self._s.refractory_s and sig.click_open and sig.other_open:
            self._enter(_State.OPEN, t)

    def update(
        self,
        openness_left: float | None,
        openness_right: float | None,
        t: float,
        ear_norm: tuple[float, float] | None = None,
    ) -> GestureEvent | None:
        if openness_left is None or openness_right is None:
            self.reset()
            return None
        sig = self._select_signal(openness_left, openness_right, ear_norm)
        if self._state is _State.OPEN:
            self._handle_open(sig, t)
            return None
        if self._state is _State.WINK:
            return self._handle_wink(sig, t)
        if self._state is _State.OTHER_WINK:
            return self._handle_other_wink(sig, t)
        if self._state is _State.BOTH:
            return self._handle_both(sig, t)
        self._handle_refractory(sig, t)
        return None

    def _enter(self, state: _State, t: float) -> None:
        self._state, self._t0, self._both_streak = state, t, 0

    def _fire(self, event: GestureEvent, t: float) -> GestureEvent:
        self._enter(_State.REFRACTORY, t)
        return event
