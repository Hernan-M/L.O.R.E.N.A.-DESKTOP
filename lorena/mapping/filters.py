"""Filtros de estabilização do cursor.

Ordem no pipeline: OutlierGate → OneEuroFilter2D → FixationStabilizer.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np


class OneEuroFilter:
    """One Euro Filter (Casiez, Roussel & Vogel, CHI 2012).

    Corte adaptativo: f_c = min_cutoff + beta·|dx/dt|. Suaviza muito quando o
    sinal está parado (tremor) e pouco quando se move rápido (baixa latência).
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: float | None = None
        self._dx = 0.0
        self._t: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self._x is None or self._t is None:
            self._x, self._t = x, t
            return x
        dt = max(t - self._t, 1e-3)
        dx = (x - self._x) / dt
        self._dx = self._dx + self._alpha(self.d_cutoff, dt) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        self._x = self._x + self._alpha(cutoff, dt) * (x - self._x)
        self._t = t
        return self._x


    def set_min_cutoff(self, min_cutoff: float) -> None:
        self.min_cutoff = min_cutoff


class OneEuroFilter2D:
    """One Euro Filter 2D adaptativo para suavização em 30 FPS.

    Em modo isotrópico (padrão), utiliza a norma Euclidiana da velocidade 2D
    v = ||v||_2 para calcular uma frequência de corte única compartilhada entre
    os eixos X e Y. Isso garante invariância rotacional, prevenindo distorção
    de trajetória (curvamento) em movimentos diagonais e oblíquos.
    Zero alocações desnecessárias no hot loop a 30 FPS.
    """

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float, isotropic: bool = True) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.isotropic = isotropic
        self._fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._fy = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._x = np.zeros(2, dtype=float)
        self._dx = np.zeros(2, dtype=float)
        self._t: float | None = None
        self._initialized = False

    def set_min_cutoff(self, min_cutoff: float) -> None:
        self.min_cutoff = min_cutoff
        self._fx.set_min_cutoff(min_cutoff)
        self._fy.set_min_cutoff(min_cutoff)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._initialized = False
        self._t = None
        self._dx.fill(0.0)

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, p: np.ndarray, t: float, out: np.ndarray | None = None) -> np.ndarray:
        px = float(p[0])
        py = float(p[1])

        if not self._initialized or self._t is None:
            self._x[0] = px
            self._x[1] = py
            self._dx.fill(0.0)
            self._t = t
            self._initialized = True
            self._fx.reset()
            self._fy.reset()
            self._fx(px, t)
            self._fy(py, t)
            if out is not None:
                out[0] = px
                out[1] = py
                return out
            return self._x.copy()

        if not self.isotropic:
            res_x = self._fx(px, t)
            res_y = self._fy(py, t)
            self._x[0] = res_x
            self._x[1] = res_y
            self._t = t
            if out is not None:
                out[0] = res_x
                out[1] = res_y
                return out
            return np.array([res_x, res_y], dtype=float)

        # inv: dt >= 1e-3
        dt = max(t - self._t, 1e-3)
        raw_dx = (px - self._x[0]) / dt
        raw_dy = (py - self._x[1]) / dt

        alpha_d = self._alpha(self.d_cutoff, dt)
        self._dx[0] += alpha_d * (raw_dx - self._dx[0])
        self._dx[1] += alpha_d * (raw_dy - self._dx[1])

        # Norma Euclidiana invariante a rotações
        speed = math.hypot(self._dx[0], self._dx[1])

        cutoff = self.min_cutoff + self.beta * speed
        alpha = self._alpha(cutoff, dt)

        self._x[0] += alpha * (px - self._x[0])
        self._x[1] += alpha * (py - self._x[1])
        self._t = t

        if out is not None:
            out[0] = self._x[0]
            out[1] = self._x[1]
            return out
        return self._x.copy()


class OutlierGate:
    """Segura saltos grandes até que se confirmem por ``confirm_frames`` frames.

    Uma sacada real se mantém no novo local; um erro de detecção é isolado.
    Aceita deslocamento conhecido (``shift``, p. ex. por pose da cabeça).
    """

    def __init__(self, jump_px: float, confirm_frames: int) -> None:
        self.jump_px, self.confirm_frames = jump_px, confirm_frames
        self.reset()

    def reset(self) -> None:
        self._ref: np.ndarray | None = None
        self._pending: list[np.ndarray] = []

    def apply_shift(self, shift: np.ndarray) -> None:
        """Aplica deslocamento físico de cabeça na referência sem resetar o gate."""
        if self._ref is not None:
            self._ref = self._ref + shift

    def __call__(self, p: np.ndarray, shift: np.ndarray | None = None) -> np.ndarray:
        if self._ref is None:
            self._ref = np.asarray(p, dtype=float).copy()
            return self._ref.copy()
        ref_cand = self._ref + shift if shift is not None else self._ref
        if np.linalg.norm(p - ref_cand) <= self.jump_px:
            self._pending.clear()
            self._ref = np.asarray(p, dtype=float).copy()
            return self._ref.copy()
        if self._pending and np.linalg.norm(p - self._pending[0]) > self.jump_px:
            self._pending = []  # candidatos inconsistentes entre si: recomeça
        self._pending.append(np.asarray(p, dtype=float).copy())
        if len(self._pending) >= self.confirm_frames:
            if len(self._pending) >= 2:
                self._ref = 0.3 * self._pending[-2] + 0.7 * self._pending[-1]
            else:
                self._ref = self._pending[-1].copy()
            self._pending.clear()
        return self._ref.copy()


class FixationStabilizer:
    """Zona morta contínua C^0: núcleo estrito (0.5 R) + anel de transição quadrática suave.

    Por padrão (``smooth=False``), utiliza o modelo quadrático C^0 com ancoragem de dwell
    no raio ``R`` (testado em D1–D5). Quando ``smooth=True`` é solicitado explicitamente,
    utiliza âncora contínua com convergência assintótica (catch-up) para perseguição suave.
    """

    def __init__(
        self,
        radius_px: float,
        inner_ratio: float = 0.5,
        smooth: bool = False,
        break_mult: float = 2.5,
        catchup_rate: float = 0.25,
    ) -> None:
        self.radius_px = radius_px
        self.inner_ratio = inner_ratio
        self.smooth = smooth
        self.break_mult = break_mult
        self.catchup_rate = catchup_rate
        self.reset()

    def reset(self) -> None:
        self.center: np.ndarray | None = None
        self._anchor: np.ndarray | None = None
        self.fixation_start: float = 0.0
        self._dragging: bool = False
        self._last_p: tuple[float, float] | None = None
        self._last_t: float | None = None

    def _call_smooth(self, px: float, py: float, t: float) -> np.ndarray:
        assert self.center is not None and self._last_p is not None and self._last_t is not None
        dt = max(t - self._last_t, 1e-3)
        gaze_speed = math.hypot(px - self._last_p[0], py - self._last_p[1]) / dt
        self._last_p = (px, py)
        self._last_t = t

        dx = px - self.center[0]
        dy = py - self.center[1]
        dist = math.hypot(dx, dy)

        if dist >= self.radius_px * self.break_mult:
            self.center[0] = px
            self.center[1] = py
            self._anchor = self.center.copy()
            self.fixation_start = t
            self._dragging = False
            return self.center.copy()

        if gaze_speed < 40.0:
            if dist <= 1.0:
                self.center[0] = px
                self.center[1] = py
                self._dragging = False
            else:
                self.center[0] += dx * self.catchup_rate
                self.center[1] += dy * self.catchup_rate
            return self.center.copy()

        if dist > self.radius_px:
            excess = dist - self.radius_px
            scale = excess / dist
            self.center[0] += dx * scale
            self.center[1] += dy * scale
            self._anchor = self.center.copy()
            self._dragging = True
            self.fixation_start = t
            return self.center.copy()

        return self.center.copy()

    def __call__(self, p: np.ndarray, t: float) -> np.ndarray:
        px = float(p[0])
        py = float(p[1])
        if self.center is None or self._anchor is None:
            self.center = np.array([px, py], dtype=float)
            self._anchor = self.center.copy()
            self.fixation_start = t
            self._dragging = False
            self._last_p = (px, py)
            self._last_t = t
            return self.center.copy()

        if self.smooth:
            return self._call_smooth(px, py, t)

        p_arr = np.array([px, py], dtype=float)
        r = self.radius_px
        r_in = self.inner_ratio * r
        d = float(np.linalg.norm(p_arr - self.center))

        if d <= r_in or d < 1e-9:
            c_new = self.center
        elif d <= r:
            u = (p_arr - self.center) / d
            s = (d - r_in) / max(r - r_in, 1e-6)
            c_new = self.center + (s * s * (d - r_in)) * u
        else:
            u = (p_arr - self.center) / d
            c_new = p_arr - r_in * u

        # Ancoragem do dwell timer enquanto permanecer no raio de fixação da âncora
        dist_from_anchor = float(np.linalg.norm(c_new - self._anchor))
        if dist_from_anchor <= r:
            self.center = c_new
        else:
            self.center = c_new
            self._anchor = c_new.copy()
            self.fixation_start = t

        return self.center.copy()

    def fixation_duration(self, t: float) -> float:
        return 0.0 if self.center is None else max(0.0, t - self.fixation_start)


class DwellClicker:
    """Clique por permanência: dispara uma vez por fixação após ``dwell_s``."""

    def __init__(self, dwell_s: float) -> None:
        self.dwell_s = dwell_s
        self._fired_for: float | None = None

    def consume(self, fixation_start: float) -> None:
        """Marca uma fixação como já clicada (ex.: pela lupa) para evitar duplo clique."""
        self._fired_for = fixation_start

    def reset(self) -> None:
        """Limpa o registro da última fixação clicada."""
        self._fired_for = None

    def update(self, stabilizer: FixationStabilizer, t: float) -> tuple[bool, float]:
        duration = stabilizer.fixation_duration(t)
        progress = min(duration / self.dwell_s, 1.0) if self.dwell_s > 0 else 0.0
        if self._fired_for == stabilizer.fixation_start:
            return False, 0.0
        if progress >= 1.0:
            self._fired_for = stabilizer.fixation_start
            return True, 1.0
        return False, progress


class PositionHistory:
    """Buffer circular (t, p) para recuperar a posição de antes de um gesto."""

    def __init__(self, maxlen: int = 90) -> None:
        self._buf: deque[tuple[float, np.ndarray]] = deque(maxlen=maxlen)

    def push(self, t: float, p: np.ndarray) -> None:
        self._buf.append((t, np.array([float(p[0]), float(p[1])], dtype=float)))

    def at(self, t: float) -> np.ndarray | None:
        for ts, p in reversed(self._buf):
            if ts <= t:
                return p.copy()
        return self._buf[0][1].copy() if self._buf else None

    def clear(self) -> None:
        self._buf.clear()
