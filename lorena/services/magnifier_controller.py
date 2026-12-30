"""Controlador da Lupa Inteligente 3.0 (Sob Demanda + ROI Ampla + Snap Semântico UIA).

Suporta abertura sob demanda (``trigger_mode="wink_other"`` / ``"manual"``) ou automática
(``"dwell"``), persistência contra spikes isolados, escape configurável e snap magnético
sobre alvos clicáveis reais descobertos via Windows UI Automation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from lorena.config import MagnifierSettings
from lorena.domain.models import UITarget
from lorena.mapping.filters import FixationStabilizer


class MagnifierState(str, Enum):
    IDLE = "idle"
    CHARGING = "charging"   # Fixação em pré-engate (apenas trigger_mode="dwell")
    ACTIVE = "active"       # Lupa aberta na tela: fase de mira e seleção


def ease_in_cubic(t: float) -> float:
    """Interpolação cúbica de aceleração suave de 0.0 a 1.0."""
    t_clamped = max(0.0, min(1.0, float(t)))
    return 1.0 - math.pow(1.0 - t_clamped, 3)


def ease_out_cubic(t: float) -> float:
    """Interpolação cúbica de desaceleração suave de 1.0 a 0.0."""
    t_clamped = max(0.0, min(1.0, float(t)))
    return math.pow(1.0 - t_clamped, 3)


@dataclass(frozen=True)
class MagnifierStatus:
    state: MagnifierState
    center: tuple[float, float] | None = None
    charge_progress: float = 0.0
    aim_progress: float = 0.0
    zoom_factor: float = 2.0
    lens_radius_px: int = 220
    real_target: tuple[float, float] | None = None
    window_pos: tuple[int, int] | None = None
    fired_click: bool = False
    roi_center: tuple[float, float] | None = None
    targets: tuple[UITarget, ...] = ()
    snapped_target: UITarget | None = None


class MagnifierController:
    """Máquina de estados para ativação, mira semântica e clique por lupa de precisão."""

    def __init__(self, settings: MagnifierSettings, screen_size: tuple[int, int] = (1920, 1080)) -> None:
        self._s = settings
        self._screen_size = screen_size
        self.state = MagnifierState.IDLE
        self.center: np.ndarray | None = None
        self.window_pos: tuple[int, int] | None = None
        self.roi_center: np.ndarray | None = None
        self._roi_rect: tuple[int, int, int, int] | None = None
        self._targets: tuple[UITarget, ...] = ()
        self._opened_for_fixation: float | None = None
        self._escape_since: float | None = None
        self._wide_saccade_streak: int = 0
        self._aim_start_t: float | None = None
        self._aim_anchor: np.ndarray | None = None
        self._click_fired: bool = False

    @property
    def roi_rect(self) -> tuple[int, int, int, int] | None:
        return self._roi_rect

    def set_targets(self, targets: tuple[UITarget, ...]) -> None:
        """Atualiza os alvos clicáveis descobertos na ROI atual."""
        self._targets = targets if self.state is MagnifierState.ACTIVE else ()

    def set_screen_size(self, size: tuple[int, int]) -> None:
        self._screen_size = size

    def _clear_active_state(self) -> None:
        self.state = MagnifierState.IDLE
        self.center = None
        self.window_pos = None
        self.roi_center = None
        self._roi_rect = None
        self._targets = ()
        self._escape_since = None
        self._wide_saccade_streak = 0
        self._aim_start_t = None
        self._aim_anchor = None
        self._click_fired = False

    def reset(self) -> None:
        self._clear_active_state()
        self._opened_for_fixation = None

    def dismiss(self, fixation_start: float | None = None) -> None:
        """Fecha a lupa imediatamente sem reabrir na mesma fixação."""
        self._clear_active_state()
        if fixation_start is not None:
            self._opened_for_fixation = fixation_start

    def _project_free_target(self, gaze_pos: np.ndarray) -> np.ndarray:
        if self.center is None:
            return np.asarray(gaze_pos, dtype=float)
        if self.roi_center is not None and self.window_pos is not None:
            diameter = float(self._s.lens_radius_px * 2)
            wx, wy = self.window_pos
            lx = float(gaze_pos[0]) - float(wx)
            ly = float(gaze_pos[1]) - float(wy)
            real_x = self.roi_center[0] + (lx - diameter / 2.0) / self._s.zoom_factor
            real_y = self.roi_center[1] + (ly - diameter / 2.0) / self._s.zoom_factor
            sw, sh = self._screen_size
            return np.array(
                [np.clip(real_x, 0.0, float(sw - 1)), np.clip(real_y, 0.0, float(sh - 1))],
                dtype=float,
            )
        offset = np.asarray(gaze_pos, dtype=float) - self.center
        return self.center + offset / self._s.zoom_factor

    def _find_snapped_target(self, real_pos: np.ndarray) -> UITarget | None:
        if not self._s.semantic_snap or not self._targets:
            return None
        px, py = float(real_pos[0]), float(real_pos[1])
        containing = [item for item in self._targets if item.contains(px, py)]
        if containing:
            return min(containing, key=lambda item: item.width * item.height)
        radius = float(self._s.snap_radius_px)
        nearest = min(self._targets, key=lambda item: item.distance_to_point(px, py))
        return nearest if nearest.distance_to_point(px, py) <= radius else None

    def resolve_target(self, gaze_pos: np.ndarray) -> tuple[np.ndarray, UITarget | None]:
        """Retorna ``(coordenada_real, alvo_snappado)`` aplicando snap magnético quando ativo."""
        free_pos = self._project_free_target(gaze_pos)
        snapped = self._find_snapped_target(free_pos)
        if snapped is None:
            return free_pos, None
        cx, cy = snapped.center
        return np.array([cx, cy], dtype=float), snapped

    def map_to_real_screen(self, gaze_pos: np.ndarray) -> np.ndarray:
        """Converte uma posição olhada dentro da lente na coordenada real final."""
        return self.resolve_target(gaze_pos)[0]

    def _aim_dwell_allowed(self, allow_aim_click: bool) -> bool:
        return allow_aim_click and self._s.mode == "zoom_and_click"

    def _roi_center_tuple(self) -> tuple[float, float] | None:
        if self.roi_center is None:
            return None
        return (float(self.roi_center[0]), float(self.roi_center[1]))

    def _build_active_status(
        self,
        gaze_pos: np.ndarray,
        aim_progress: float = 0.0,
        fired_click: bool = False,
    ) -> MagnifierStatus:
        assert self.center is not None
        real_target, snapped = self.resolve_target(gaze_pos)
        return MagnifierStatus(
            state=MagnifierState.ACTIVE,
            center=(float(self.center[0]), float(self.center[1])),
            charge_progress=1.0,
            aim_progress=aim_progress,
            zoom_factor=self._s.zoom_factor,
            lens_radius_px=self._s.lens_radius_px,
            real_target=(float(real_target[0]), float(real_target[1])),
            window_pos=self.window_pos,
            fired_click=fired_click,
            roi_center=self._roi_center_tuple(),
            targets=self._targets,
            snapped_target=snapped,
        )

    def _compute_geometry(self, cx: float, cy: float) -> None:
        sw, sh = self._screen_size
        diameter = int(self._s.lens_radius_px * 2)
        win_x = max(0, min(sw - diameter, int(cx - diameter // 2)))
        win_y = max(0, min(sh - diameter, int(cy - diameter // 2)))
        self.window_pos = (win_x, win_y)

        zoom = max(1.0, float(self._s.zoom_factor))
        roi_size = max(32, int(round(diameter / zoom)))
        src_x = max(0, min(sw - roi_size, int(cx - roi_size // 2)))
        src_y = max(0, min(sh - roi_size, int(cy - roi_size // 2)))
        self._roi_rect = (src_x, src_y, src_x + roi_size, src_y + roi_size)
        self.roi_center = np.array([src_x + roi_size / 2.0, src_y + roi_size / 2.0], dtype=float)

    def _arm_aim_dwell(self, anchor: np.ndarray, t: float, allow_aim_click: bool) -> None:
        if self._aim_dwell_allowed(allow_aim_click):
            self._aim_anchor = anchor.copy()
            self._aim_start_t = t
        else:
            self._aim_anchor = None
            self._aim_start_t = None
        self._click_fired = False

    def open_at(
        self,
        anchor_pos: np.ndarray,
        t: float,
        fixation_start: float | None = None,
    ) -> MagnifierStatus:
        """Abre a lupa imediatamente centrada em ``anchor_pos``."""
        if not self._s.enabled:
            return MagnifierStatus(MagnifierState.IDLE)
        anchor = np.asarray(anchor_pos, dtype=float)
        self._compute_geometry(float(anchor[0]), float(anchor[1]))
        self.state = MagnifierState.ACTIVE
        self.center = anchor.copy()
        self._targets = ()
        self._opened_for_fixation = fixation_start
        self._escape_since = None
        self._wide_saccade_streak = 0
        self._arm_aim_dwell(anchor, t, allow_aim_click=False)
        return self._build_active_status(anchor)

    def toggle(
        self,
        anchor_pos: np.ndarray,
        t: float,
        fixation_start: float | None = None,
    ) -> MagnifierStatus:
        """Alterna abertura/fechamento sob demanda sem disparar abertura involuntária."""
        if self.state is MagnifierState.ACTIVE:
            self.dismiss(fixation_start)
            return MagnifierStatus(MagnifierState.IDLE)
        return self.open_at(anchor_pos, t, fixation_start=fixation_start)

    def _update_aim_dwell(
        self,
        aim_radius: float,
        gaze_pos: np.ndarray,
        t: float,
        allow_aim_click: bool,
    ) -> tuple[float, bool]:
        if not self._aim_dwell_allowed(allow_aim_click):
            self._aim_anchor = None
            self._aim_start_t = None
            return 0.0, False
        gaze_arr = np.asarray(gaze_pos, dtype=float)
        if (
            self._aim_anchor is None
            or self._aim_start_t is None
            or float(np.linalg.norm(gaze_arr - self._aim_anchor)) > aim_radius
        ):
            self._aim_anchor = gaze_arr.copy()
            self._aim_start_t = t
        aim_duration = max(0.0, t - self._aim_start_t)
        aim_progress = min(max(aim_duration / max(self._s.aim_dwell_s, 1e-3), 0.0), 1.0)
        if aim_progress >= 1.0 and not self._click_fired:
            self._click_fired = True
            return aim_progress, True
        return aim_progress, False

    def _lens_center(self) -> np.ndarray:
        assert self.center is not None
        if self.window_pos is not None:
            wx, wy = self.window_pos
            radius = float(self._s.lens_radius_px)
            return np.array([wx + radius, wy + radius], dtype=float)
        return self.center

    def _check_escape(self, dist: float, t: float, fixation_start: float) -> bool:
        escape_radius = self._s.lens_radius_px + self._s.escape_margin_px
        if dist > escape_radius * 2.5:
            self._wide_saccade_streak += 1
            if self._wide_saccade_streak >= max(1, self._s.wide_saccade_confirm_frames):
                self.dismiss(fixation_start)
                return True
        else:
            self._wide_saccade_streak = 0
        if dist > escape_radius:
            if self._escape_since is None:
                self._escape_since = t
            elif t - self._escape_since >= self._s.escape_hold_s:
                self.dismiss(fixation_start)
                return True
        else:
            self._escape_since = None
        return False

    def _update_active(
        self,
        stabilizer: FixationStabilizer,
        gaze_pos: np.ndarray,
        t: float,
        *,
        allow_aim_click: bool,
    ) -> MagnifierStatus:
        dist = float(np.linalg.norm(gaze_pos - self._lens_center()))
        if self._check_escape(dist, t, stabilizer.fixation_start):
            return MagnifierStatus(MagnifierState.IDLE)
        escape_radius = self._s.lens_radius_px + self._s.escape_margin_px
        if dist > escape_radius:
            self._aim_anchor = None
            self._aim_start_t = None
            return self._build_active_status(gaze_pos, 0.0, False)
        aim_radius = max(float(stabilizer.radius_px), 15.0)
        aim_progress, fired_click = self._update_aim_dwell(aim_radius, gaze_pos, t, allow_aim_click)
        return self._build_active_status(gaze_pos, aim_progress, fired_click)

    def _build_charging_status(self, center: np.ndarray, duration: float) -> MagnifierStatus:
        t_charge, t_trigger = self._s.charge_dwell_s, self._s.trigger_dwell_s
        progress = min(max((duration - t_charge) / max(t_trigger - t_charge, 1e-3), 0.0), 1.0)
        self.state = MagnifierState.CHARGING
        return MagnifierStatus(
            state=MagnifierState.CHARGING,
            center=(float(center[0]), float(center[1])),
            charge_progress=progress,
            zoom_factor=self._s.zoom_factor,
            lens_radius_px=self._s.lens_radius_px,
        )

    def _update_dwell_trigger(
        self,
        stabilizer: FixationStabilizer,
        gaze_pos: np.ndarray,
        t: float,
        *,
        allow_aim_click: bool,
    ) -> MagnifierStatus:
        duration = stabilizer.fixation_duration(t)
        if stabilizer.center is None or duration <= 0:
            self.reset()
            return MagnifierStatus(MagnifierState.IDLE)
        if self._opened_for_fixation == stabilizer.fixation_start:
            return MagnifierStatus(MagnifierState.IDLE)
        if self._s.charge_dwell_s <= duration < self._s.trigger_dwell_s:
            return self._build_charging_status(stabilizer.center, duration)
        if duration >= self._s.trigger_dwell_s:
            self.open_at(stabilizer.center, t, fixation_start=stabilizer.fixation_start)
            self._arm_aim_dwell(np.asarray(gaze_pos, dtype=float), t, allow_aim_click)
            return self._build_active_status(gaze_pos)
        self.state = MagnifierState.IDLE
        return MagnifierStatus(MagnifierState.IDLE)

    def update(
        self,
        stabilizer: FixationStabilizer,
        gaze_pos: np.ndarray,
        t: float,
        *,
        allow_aim_click: bool = True,
    ) -> MagnifierStatus:
        if not self._s.enabled:
            if self.state is not MagnifierState.IDLE:
                self.reset()
            return MagnifierStatus(MagnifierState.IDLE)
        if self.state is MagnifierState.ACTIVE and self.center is not None:
            return self._update_active(stabilizer, gaze_pos, t, allow_aim_click=allow_aim_click)
        if self._s.trigger_mode != "dwell":
            return MagnifierStatus(MagnifierState.IDLE)
        return self._update_dwell_trigger(stabilizer, gaze_pos, t, allow_aim_click=allow_aim_click)
