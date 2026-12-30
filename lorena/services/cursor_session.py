"""Sessão de controle do cursor: features → pixel filtrado → cursor + gestos.

Roda na thread de visão (baixa latência). Estados de rastreio:
TRACKING → DEGRADED (baixa confiança) → LOST (sem rosto > lost_after_s).
Em LOST o cursor fica parado (não "voa") e o filtro é reiniciado na volta.
"""
from __future__ import annotations

import logging
import math
import threading
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from lorena.config import Settings
from lorena.domain.models import GazeFeatures, GestureEvent, SessionStatus, TrackingState, UITarget
from lorena.infra.ui_targets import AsyncTargetScanner, NullTargetProvider, UITargetProvider
from lorena.mapping.filters import (
    DwellClicker,
    FixationStabilizer,
    OneEuroFilter,
    OneEuroFilter2D,
    OutlierGate,
    PositionHistory,
)
from lorena.mapping.gaze_mapper import GazeMapper
from lorena.mapping.geometry import DEFAULT_PITCH_MM, deg_to_px
from lorena.services.cursor import Cursor
from lorena.services.magnifier_controller import MagnifierController, MagnifierState, MagnifierStatus
from lorena.vision.blink_detector import BlinkDetector

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SessionContext:
    """Dependências opcionais e metadados físicos da sessão de cursor."""

    calibration_luma: float | None = None
    pixel_pitch_mm: float | None = None
    target_provider: UITargetProvider | None = None


class CursorSession:
    def __init__(
        self,
        mapper: GazeMapper,
        cursor: Cursor,
        settings: Settings,
        context: SessionContext | None = None,
    ) -> None:
        ctx = context or SessionContext()
        self._mapper = mapper
        self._cursor = cursor
        self._s = settings
        self._init_spatial_filters(ctx.pixel_pitch_mm)
        self._init_gestures_and_magnifier(ctx.target_provider)
        self._init_runtime_state(ctx.calibration_luma)

    def _init_spatial_filters(self, pixel_pitch_mm: float | None) -> None:
        f = self._s.filters
        pitch = pixel_pitch_mm or DEFAULT_PITCH_MM
        ppd = deg_to_px(1.0, pitch, f.viewing_distance_mm)
        jump_px = f.jump_deg * ppd if f.jump_deg > 0 else f.jump_px
        self._fix_radius = f.fixation_radius_deg * ppd if f.fixation_radius_deg > 0 else f.fixation_radius_px
        self._noise_ref_px = max(f.noise_ref_deg * ppd, 1.0)
        self._gate = OutlierGate(jump_px, f.confirm_frames)
        self._euro = OneEuroFilter2D(
            f.min_cutoff, f.beta, f.d_cutoff, isotropic=getattr(f, "isotropic_smoothing", True)
        )
        self._stabilizer = FixationStabilizer(
            self._fix_radius,
            smooth=getattr(f, "smooth_deadzone", False),
            break_mult=getattr(f, "break_deadzone_mult", 2.5),
            catchup_rate=getattr(f, "catchup_rate", 0.25),
        )
        self._euro_yaw = OneEuroFilter(min_cutoff=1.2, beta=0.15, d_cutoff=1.0)
        self._euro_pitch = OneEuroFilter(min_cutoff=1.2, beta=0.15, d_cutoff=1.0)
        self._euro_hx = OneEuroFilter(min_cutoff=1.0, beta=0.10, d_cutoff=1.0)
        self._euro_hy = OneEuroFilter(min_cutoff=1.0, beta=0.10, d_cutoff=1.0)
        self._euro_lid = OneEuroFilter(min_cutoff=1.5, beta=0.20, d_cutoff=1.0)

    def _init_gestures_and_magnifier(self, target_provider: UITargetProvider | None) -> None:
        mag_cfg = getattr(self._s, "magnifier", None)
        allow_other_eye = bool(
            self._s.blink.other_eye_magnifier
            and mag_cfg is not None
            and mag_cfg.enabled
            and mag_cfg.trigger_mode == "wink_other"
        )
        blink_cfg = replace(self._s.blink, other_eye_magnifier=allow_other_eye)
        self._dwell = DwellClicker(self._s.tracking.dwell_s)
        self._blink = BlinkDetector(blink_cfg)
        self._magnifier = (
            MagnifierController(mag_cfg, screen_size=self._mapper.screen_size) if mag_cfg is not None else None
        )
        self._scanner = AsyncTargetScanner(target_provider or NullTargetProvider())
        self._targets_lock = threading.Lock()
        self._pending_targets: tuple[UITarget, ...] | None = None
        self._last_mag_status: MagnifierStatus | None = None

    def _init_runtime_state(self, calibration_luma: float | None) -> None:
        self._history = PositionHistory()
        self._frozen_at: np.ndarray | None = None
        self._last_seen: float | None = None
        self._state = TrackingState.TRACKING
        self._paused = False
        self._blink_freeze_frames = 0
        self._freeze_confirm_frames = getattr(self._s.filters, "freeze_confirm_frames", 2)
        self._buf_euro = np.zeros(2, dtype=float)
        self._buf_dispatch = np.zeros(2, dtype=float)
        self._prev: GazeFeatures | None = None
        self._hold_until = 0.0
        self._jitter: deque[float] = deque(maxlen=30)
        self._last_raw: np.ndarray | None = None
        self._cal_luma = calibration_luma
        self._luma_ema: float | None = None
        self._noise_ema: float | None = None
        self._drift_since: float | None = None
        self._vel_filtered = np.zeros(2, dtype=float)
        self._last_euro_p: np.ndarray | None = None
        self._last_euro_t: float | None = None
        self._saccade_dir: np.ndarray | None = None
        self._last_dispatch: np.ndarray | None = None

    @property
    def paused(self) -> bool:
        return self._paused

    def close(self) -> None:
        """Encerra recursos assíncronos associados à sessão (scanner UIA)."""
        self._scanner.close()

    def _cancel_target_scan(self) -> None:
        self._scanner.cancel()
        with self._targets_lock:
            self._pending_targets = None

    def _request_semantic_targets(self) -> None:
        if self._magnifier is None or not getattr(self._s.magnifier, "semantic_snap", True):
            return
        roi_rect = self._magnifier.roi_rect
        if roi_rect is not None:
            self._scanner.request(roi_rect, self._on_targets_ready)

    def _on_targets_ready(self, targets: tuple[UITarget, ...]) -> None:
        with self._targets_lock:
            self._pending_targets = targets

    def _consume_pending_targets(self) -> None:
        with self._targets_lock:
            targets = self._pending_targets
            self._pending_targets = None
        if targets is not None and self._magnifier is not None:
            self._magnifier.set_targets(targets)

    def _allow_mag_dwell(self) -> bool:
        return (
            self._s.tracking.click_mode in ("dwell", "both")
            and getattr(self._s.magnifier, "mode", "zoom_and_click") == "zoom_and_click"
        )

    def _resolve_toggle_anchor(self) -> np.ndarray:
        for candidate in (self._frozen_at, self._last_dispatch, self._stabilizer.center):
            if candidate is not None:
                return candidate
        sw, sh = self._mapper.screen_size
        return np.array([sw / 2.0, sh / 2.0], dtype=float)

    def _handle_toggle_magnifier(self, t: float) -> SessionStatus:
        self._frozen_at = None
        if (
            self._magnifier is None
            or not self._s.magnifier.enabled
            or self._s.magnifier.trigger_mode != "wink_other"
        ):
            return SessionStatus(self._state, 0.0, None, magnifier=self._last_mag_status)
        anchor = self._resolve_toggle_anchor()
        mag_status = self._magnifier.toggle(anchor, t, fixation_start=self._stabilizer.fixation_start)
        if mag_status.state is MagnifierState.ACTIVE:
            self._request_semantic_targets()
            self._last_mag_status = mag_status
            if mag_status.real_target is not None:
                self._cursor.move_to(np.array(mag_status.real_target, dtype=float))
        else:
            self._cancel_target_scan()
            self._last_mag_status = None
        return SessionStatus(self._state, 0.0, GestureEvent.TOGGLE_MAGNIFIER, magnifier=mag_status)

    def _reset_filters(self) -> None:
        for flt in (
            self._gate, self._euro, self._stabilizer, self._dwell,
            self._euro_yaw, self._euro_pitch, self._euro_hx, self._euro_hy, self._euro_lid,
        ):
            flt.reset()
        self._cancel_target_scan()
        if self._magnifier is not None:
            self._magnifier.reset()
        self._last_mag_status = None
        self._history.clear()
        self._jitter.clear()
        self._last_raw = self._noise_ema = self._prev = None
        self._last_euro_p = self._last_euro_t = self._saccade_dir = self._last_dispatch = None
        self._hold_until = 0.0
        self._vel_filtered.fill(0.0)
        self._blink_freeze_frames = 0

    def _handle_missing_face(self, t: float) -> SessionStatus:
        self._blink.reset()
        self._frozen_at = None
        if self._last_seen is None or t - self._last_seen > self._s.tracking.lost_after_s:
            if self._state is not TrackingState.LOST:
                self._reset_filters()
            self._state = TrackingState.LOST
            return SessionStatus(TrackingState.PAUSED if self._paused else self._state)
        return SessionStatus(
            TrackingState.PAUSED if self._paused else self._state,
            magnifier=self._last_mag_status,
        )

    def _handle_freeze(self, t: float) -> SessionStatus:
        self._blink_freeze_frames += 1
        freeze_elapsed = t - getattr(self._blink, "_t0", t)
        confirmed = self._blink_freeze_frames >= self._freeze_confirm_frames or freeze_elapsed >= 0.050
        if confirmed and self._frozen_at is None:
            self._frozen_at = self._history.at(t - self._s.blink.freeze_rollback_s)
            if self._frozen_at is not None:
                is_active = self._magnifier is not None and self._magnifier.state is MagnifierState.ACTIVE
                target = self._magnifier.map_to_real_screen(self._frozen_at) if is_active else self._frozen_at
                self._cursor.move_to(target)
        return SessionStatus(self._state, 0.0, None, magnifier=self._last_mag_status)

    def _handle_click_event(self, event: GestureEvent, t: float) -> SessionStatus | None:
        if self._frozen_at is None:
            self._frozen_at = self._history.at(t - self._s.blink.freeze_rollback_s)
        button = "right" if event is GestureEvent.RIGHT_CLICK else "left"
        zoom_active = (
            self._magnifier is not None
            and self._magnifier.state is MagnifierState.ACTIVE
            and getattr(self._s.magnifier, "mode", "zoom_and_click") == "zoom_and_click"
        )
        if zoom_active and self._magnifier is not None:
            ref_pos = self._frozen_at if self._frozen_at is not None else self._resolve_toggle_anchor()
            self._cursor.move_to(self._magnifier.map_to_real_screen(ref_pos))
            self._cursor.click(button)
            self._magnifier.dismiss(self._stabilizer.fixation_start)
            self._dwell.consume(self._stabilizer.fixation_start)
            self._cancel_target_scan()
            self._last_mag_status = None
            self._frozen_at = None
            return SessionStatus(self._state, 0.0, event, magnifier=MagnifierStatus(MagnifierState.IDLE))
        if self._frozen_at is not None:
            self._cursor.move_to(self._frozen_at)
        self._cursor.click(button)
        self._frozen_at = None
        return None

    def _filter_pose(self, f: GazeFeatures, t: float) -> GazeFeatures:
        return replace(
            f,
            yaw=self._euro_yaw(f.yaw, t),
            pitch=self._euro_pitch(f.pitch, t),
            head_x=self._euro_hx(f.head_x, t),
            head_y=self._euro_hy(f.head_y, t),
            lid=self._euro_lid(f.lid, t),
        )

    def _compute_kinematic_lead(self, p_euro: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        flt = self._s.filters
        v_thresh = getattr(flt, "saccade_velocity_threshold", 80.0)
        if not getattr(flt, "kinematic_prediction", False):
            self._last_euro_p = p_euro.copy()
            self._last_euro_t = t
            return np.zeros(2, dtype=float), np.zeros(2, dtype=float), 0.0
        dt = (t - self._last_euro_t) if self._last_euro_t is not None else 0.0
        inst_vel = (p_euro - self._last_euro_p) / dt if (self._last_euro_p is not None and 1e-4 <= dt <= 0.5) else np.zeros(2, dtype=float)
        speed_inst = float(np.linalg.norm(inst_vel))
        speed_filt = float(np.linalg.norm(self._vel_filtered))
        dot = float(np.dot(inst_vel, self._vel_filtered))
        if speed_inst < speed_filt or dot <= 0.0:
            brake = float(np.clip(speed_inst / max(speed_filt, 1.0), 0.0, 1.0))
            self._vel_filtered = inst_vel.copy()
            speed_filt = speed_inst
        else:
            self._vel_filtered = 0.6 * inst_vel + 0.4 * self._vel_filtered
            speed_filt = float(np.linalg.norm(self._vel_filtered))
            brake = 1.0
        self._last_euro_p = p_euro.copy()
        self._last_euro_t = t
        if speed_filt <= v_thresh:
            return np.zeros(2, dtype=float), inst_vel, speed_filt
        w = float(np.clip((speed_filt - v_thresh) / max(v_thresh * 2.0, 1.0), 0.0, 1.0)) * brake
        self._saccade_dir = self._vel_filtered / max(speed_filt, 1e-6)
        return self._vel_filtered * (getattr(flt, "lead_time_s", 0.020) * w), inst_vel, speed_filt

    def _apply_monotonic_hold(
        self,
        p_euro: np.ndarray,
        p: np.ndarray,
        p_dispatch: np.ndarray,
        motion: tuple[np.ndarray, float],
    ) -> np.ndarray:
        inst_vel, speed_filt = motion
        if self._saccade_dir is None or self._last_dispatch is None:
            return p_dispatch
        v_thresh = getattr(self._s.filters, "saccade_velocity_threshold", 80.0)
        is_reversal = (
            float(np.dot(inst_vel, self._saccade_dir)) < -5.0
            or float(np.dot(p_euro - self._last_dispatch, self._saccade_dir)) < -0.5 * self._fix_radius
        )
        if is_reversal:
            self._saccade_dir = None
            return p_dispatch
        if float(np.dot(p_dispatch - self._last_dispatch, self._saccade_dir)) < 0.0:
            p_dispatch = self._last_dispatch.copy()
        if speed_filt <= v_thresh:
            if float(np.dot(p - self._last_dispatch, self._saccade_dir)) < 0.0 and float(np.linalg.norm(p - p_dispatch)) <= self._fix_radius:
                self._stabilizer.center = p_dispatch.copy()
            self._saccade_dir = None
        return p_dispatch

    def _update_magnifier_and_dwell(
        self,
        p: np.ndarray,
        t: float,
        event: GestureEvent | None,
    ) -> tuple[MagnifierStatus | None, float, GestureEvent | None]:
        allow_mag_dwell = self._allow_mag_dwell()
        prev_state = self._magnifier.state if self._magnifier is not None else MagnifierState.IDLE
        mag_status = (
            self._magnifier.update(self._stabilizer, p, t, allow_aim_click=allow_mag_dwell)
            if self._magnifier is not None
            else None
        )
        if mag_status is not None and mag_status.state is MagnifierState.ACTIVE and prev_state is not MagnifierState.ACTIVE:
            self._request_semantic_targets()
        elif (mag_status is None or mag_status.state is MagnifierState.IDLE) and prev_state is MagnifierState.ACTIVE:
            self._cancel_target_scan()

        if mag_status is not None and mag_status.state is MagnifierState.ACTIVE and mag_status.real_target is not None:
            self._cursor.move_to(np.array(mag_status.real_target, dtype=float))
        else:
            self._cursor.move_to(self._buf_dispatch)

        if allow_mag_dwell and mag_status is not None and mag_status.fired_click and event is None:
            if mag_status.real_target is not None:
                self._cursor.move_to(np.array(mag_status.real_target, dtype=float))
            self._cursor.click("left")
            self._magnifier.dismiss(self._stabilizer.fixation_start)
            self._dwell.consume(self._stabilizer.fixation_start)
            self._cancel_target_scan()
            mag_status = MagnifierStatus(MagnifierState.IDLE)
            event = GestureEvent.DWELL_CLICK

        dwell_progress = 0.0
        if self._s.tracking.click_mode in ("dwell", "both"):
            if self._magnifier is not None and self._magnifier.state is MagnifierState.ACTIVE:
                dwell_progress = mag_status.aim_progress if mag_status is not None else 0.0
            else:
                fired, dwell_progress = self._dwell.update(self._stabilizer, t)
                if fired and event is None:
                    self._cursor.click("left")
                    event = GestureEvent.DWELL_CLICK
        self._last_mag_status = (
            mag_status if (mag_status is not None and mag_status.state is not MagnifierState.IDLE) else None
        )
        return mag_status, dwell_progress, event

    def _read_blink_event(self, f: GazeFeatures, t: float) -> GestureEvent | None:
        ear_norm = (
            (f.ear_norm_left, f.ear_norm_right)
            if (f.ear_norm_left is not None and f.ear_norm_right is not None)
            else None
        )
        return self._blink.update(f.openness_left, f.openness_right, t, ear_norm=ear_norm)

    def _step_tracking_cursor(self, f_clean: GazeFeatures, prev: GazeFeatures | None, t: float) -> np.ndarray:
        flt = self._s.filters
        p_raw = self._mapper.predict(f_clean)
        self._update_noise(p_raw)
        shift = self._mapper.pose_shift(prev, f_clean) if prev is not None else None
        p_euro = self._euro(self._gate(p_raw, shift), t, out=self._buf_euro)
        v_lead, inst_vel, speed_filt = self._compute_kinematic_lead(p_euro, t)
        self._stabilizer.radius_px = self._fix_radius * (flt.edge_deadzone_scale if self._near_edge(p_euro) else 1.0)
        p = self._stabilizer(p_euro, t)
        p_dispatch = self._apply_monotonic_hold(p_euro, p, p + v_lead, (inst_vel, speed_filt))
        w_screen, h_screen = self._mapper.screen_size
        self._buf_dispatch[0] = float(np.clip(p_dispatch[0], 0.0, float(w_screen - 1)))
        self._buf_dispatch[1] = float(np.clip(p_dispatch[1], 0.0, float(h_screen - 1)))
        self._last_dispatch = self._buf_dispatch.copy()
        self._history.push(t, p)
        return p

    def on_frame(self, f: GazeFeatures | None, t: float) -> SessionStatus:
        if f is None:
            return self._handle_missing_face(t)
        self._last_seen = t
        self._consume_pending_targets()
        event = self._read_blink_event(f, t)
        if event is GestureEvent.TOGGLE_PAUSE:
            self._paused = not self._paused
            log.info("Rastreio %s por gesto.", "pausado" if self._paused else "retomado")
            self._reset_filters()
            return SessionStatus(TrackingState.PAUSED if self._paused else TrackingState.TRACKING, 0.0, event)
        if self._paused:
            return SessionStatus(TrackingState.PAUSED)
        if self._s.tracking.click_mode == "dwell" and event in (GestureEvent.CLICK, GestureEvent.RIGHT_CLICK):
            event = None
        if self._blink.freeze:
            return self._handle_freeze(t)
        self._blink_freeze_frames = 0
        if event is GestureEvent.TOGGLE_MAGNIFIER:
            return self._handle_toggle_magnifier(t)
        if event is not None:
            closed_status = self._handle_click_event(event, t)
            if closed_status is not None:
                return closed_status

        f_clean = self._filter_pose(f, t)
        if not (math.isfinite(f_clean.h) and math.isfinite(f_clean.v)):
            return SessionStatus(self._state, 0.0, event, magnifier=self._last_mag_status)
        if self._state is TrackingState.LOST:
            self._reset_filters()
        out_of_range = self._mapper.pose_out_of_range(f_clean)
        self._state = TrackingState.DEGRADED if (f_clean.quality < self._s.tracking.degraded_quality or out_of_range) else TrackingState.TRACKING
        hint = "head" if out_of_range else ("light" if self._light_hint(f_clean, t) else None)
        if self._head_rate_deg_s(f_clean) > self._s.filters.head_rate_deg_s:
            self._hold_until = t + self._s.filters.head_hold_s
        prev, self._prev = self._prev, f_clean
        if t < self._hold_until:
            if prev is not None:
                self._gate.apply_shift(self._mapper.pose_shift(prev, f_clean))
            self._vel_filtered.fill(0.0)
            self._last_euro_p = self._last_euro_t = None
            return SessionStatus(self._state, 0.0, event, hint, magnifier=self._last_mag_status)

        p = self._step_tracking_cursor(f_clean, prev, t)
        mag_status, dwell_progress, event = self._update_magnifier_and_dwell(p, t, event)
        return SessionStatus(self._state, dwell_progress, event, hint, magnifier=mag_status)

    def _head_rate_deg_s(self, f: GazeFeatures) -> float:
        if self._prev is None:
            return 0.0
        dt = f.timestamp - self._prev.timestamp
        return 0.0 if dt <= 1e-3 else math.degrees(math.hypot(f.yaw - self._prev.yaw, f.pitch - self._prev.pitch)) / dt

    def _update_noise(self, p_raw: np.ndarray) -> None:
        flt = self._s.filters
        if self._last_raw is not None:
            delta = float(np.linalg.norm(p_raw - self._last_raw))
            if delta <= 0.5 * self._gate.jump_px:
                self._jitter.append(delta)
        self._last_raw = p_raw
        if flt.adaptive_noise and len(self._jitter) >= 8:
            noise = float(np.median(self._jitter))
            self._noise_ema = noise if self._noise_ema is None else (0.90 * self._noise_ema + 0.10 * noise)
            self._euro.set_min_cutoff(flt.min_cutoff / float(np.clip(self._noise_ema / self._noise_ref_px, 1.0, 3.0)))

    def _near_edge(self, p: np.ndarray) -> bool:
        w, h = self._mapper.screen_size
        fr = self._s.filters.edge_frac
        return bool(p[0] < fr * w or p[0] > (1 - fr) * w or p[1] < fr * h or p[1] > (1 - fr) * h)

    def _light_hint(self, f: GazeFeatures, t: float) -> bool:
        if not self._cal_luma or f.face_luma <= 0:
            return False
        self._luma_ema = f.face_luma if self._luma_ema is None else self._luma_ema + 0.05 * (f.face_luma - self._luma_ema)
        tr = self._s.tracking
        if abs(self._luma_ema - self._cal_luma) / self._cal_luma > tr.luma_drift_frac:
            self._drift_since = t if self._drift_since is None else self._drift_since
            return t - self._drift_since >= tr.luma_drift_s
        self._drift_since = None
        return False
