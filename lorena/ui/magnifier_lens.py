"""Lente de Aumento Inteligente (Lupa 3.0 — Sob Demanda, Click-Through e Snap Semântico).

Exibe um overlay circular transparente a cliques (diâmetro padrão 440 px, ROI 220×220 px @ 2.0×)
com snapshot limpo (live refresh opcional), animações cúbicas Ease-In/Ease-Out, cache de textura
em escala 1.0 (sem re-resize a 30 FPS) e destaque visual dos alvos clicáveis via UI Automation.
"""
from __future__ import annotations

import logging
import math
import sys
import tkinter as tk

from PIL import Image, ImageDraw, ImageTk

from lorena.config import MagnifierSettings
from lorena.domain.models import UITarget
from lorena.infra import platform
from lorena.infra.screen_capture import ScreenCapture
from lorena.services.magnifier_controller import (
    MagnifierState,
    MagnifierStatus,
    ease_in_cubic,
    ease_out_cubic,
)
from lorena.ui import theme

log = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"
TRANSPARENT_COLOR = "#000001"
AIM_PROGRESS_COLOR = "#00e676"  # Verde esmeralda de confirmação de mira


def compute_lens_reticle_pos(status: MagnifierStatus, diameter: int) -> tuple[float, float] | None:
    """Calcula a posição (lx, ly) do retículo na janela da lente usando a ROI real clampeada."""
    ref = status.roi_center if status.roi_center is not None else status.center
    if status.real_target is None or ref is None:
        return None
    ref_x, ref_y = ref
    rx, ry = status.real_target
    zoom = status.zoom_factor
    lx = (rx - ref_x) * zoom + diameter / 2.0
    ly = (ry - ref_y) * zoom + diameter / 2.0
    bound = max(10.0, float(diameter - 10))
    return (max(10.0, min(bound, lx)), max(10.0, min(bound, ly)))


def project_rect_to_lens(
    target: UITarget,
    status: MagnifierStatus,
    diameter: int,
) -> tuple[float, float, float, float] | None:
    """Projeta o retângulo real de um ``UITarget`` para coordenadas do canvas da lente."""
    ref = status.roi_center if status.roi_center is not None else status.center
    if ref is None:
        return None
    ref_x, ref_y = ref
    zoom = status.zoom_factor
    half = diameter / 2.0
    x1 = max(2.0, min(float(diameter - 2), (target.left - ref_x) * zoom + half))
    y1 = max(2.0, min(float(diameter - 2), (target.top - ref_y) * zoom + half))
    x2 = max(2.0, min(float(diameter - 2), (target.right - ref_x) * zoom + half))
    y2 = max(2.0, min(float(diameter - 2), (target.bottom - ref_y) * zoom + half))
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    return (x1, y1, x2, y2)


class MagnifierLens:
    """Overlay visual flutuante para a Lupa Inteligente (Zoom-and-Click 2.0)."""

    def __init__(
        self,
        root: tk.Tk,
        screen_size: tuple[int, int],
        settings: MagnifierSettings | None = None,
        screen_capture: ScreenCapture | None = None,
    ) -> None:
        self._root = root
        self._screen = screen_size
        self._s = settings or MagnifierSettings()
        self._capture = screen_capture or ScreenCapture()

        self._win = tk.Toplevel(root)
        self._win.withdraw()
        self._win.overrideredirect(True)
        self._win.attributes("-topmost", True)
        if IS_WINDOWS:
            try:
                self._win.attributes("-transparentcolor", TRANSPARENT_COLOR)
            except Exception as exc:
                log.debug("Falha ao definir transparentcolor: %s", exc)

        self._diameter = int(self._s.lens_radius_px * 2)
        self._win.geometry(f"{self._diameter}x{self._diameter}+0+0")
        self._win.update_idletasks()
        self._capture_excluded: bool = self._apply_capture_exclusion()
        self._click_through: bool = self._apply_click_through()

        self._canvas = tk.Canvas(
            self._win,
            width=self._diameter,
            height=self._diameter,
            bg=TRANSPARENT_COLOR,
            highlightthickness=0,
            bd=0,
        )
        self._canvas.pack(fill="both", expand=True)

        self._active_status: MagnifierStatus | None = None
        self._cached_roi_rgba: Image.Image | None = None
        self._current_photo: ImageTk.PhotoImage | None = None
        self._full_photo: ImageTk.PhotoImage | None = None
        self._base_image_drawn = False
        self._anim_job: str | None = None
        self._live_job: str | None = None
        self._is_opening = False
        self._is_closing = False
        self._is_fully_open = False
        self._center: tuple[float, float] = (0.0, 0.0)
        self._win_x = 0
        self._win_y = 0

    @property
    def is_visible(self) -> bool:
        return self._is_fully_open or self._is_opening or self._is_closing

    def update(self, status: MagnifierStatus | None) -> None:
        """Recebe o estado atual da lupa vindo do pipeline de visão."""
        if not self._s.enabled or status is None or status.state is MagnifierState.IDLE:
            if self._is_fully_open or self._is_opening:
                self._start_ease_out()
            elif not self._is_closing:
                self.hide()
            self._active_status = None
            return

        self._active_status = status

        if status.state is MagnifierState.CHARGING:
            self._draw_charging_ring(status)
            return

        if status.state is MagnifierState.ACTIVE:
            if not self._is_fully_open and not self._is_opening and not self._is_closing:
                self._open_lens(status)
            elif self._is_fully_open:
                self._redraw_active(status)

    def _draw_charging_ring(self, status: MagnifierStatus) -> None:
        """Exibe o anel de pré-engate da lupa com animação radial."""
        if self._is_opening or self._is_fully_open or status.center is None:
            return

        cx, cy = status.center
        ring_r = 30
        ring_d = ring_r * 2
        wx = int(cx - ring_r)
        wy = int(cy - ring_r)
        sw, sh = self._screen
        wx = max(0, min(sw - ring_d, wx))
        wy = max(0, min(sh - ring_d, wy))

        self._win.geometry(f"{ring_d}x{ring_d}+{wx}+{wy}")
        self._win.deiconify()
        self._win.lift()

        self._canvas.delete("all")
        # Anel de fundo escuro translúcido
        self._canvas.create_oval(
            3, 3, ring_d - 3, ring_d - 3, outline="#17344d", width=3
        )
        # Arco de progresso azul (0 a 359 graus)
        extent = max(1.0, min(359.0, status.charge_progress * 359.0))
        self._canvas.create_arc(
            3,
            3,
            ring_d - 3,
            ring_d - 3,
            start=90,
            extent=-extent,
            outline=theme.ACCENT,
            style="arc",
            width=3,
        )

    def _apply_capture_exclusion(self) -> bool:
        try:
            return platform.exclude_window_from_capture(int(self._win.winfo_id()))
        except tk.TclError as exc:
            log.debug("Não foi possível obter HWND da lente: %s", exc)
            return False

    def _apply_click_through(self) -> bool:
        try:
            return platform.enable_window_click_through(int(self._win.winfo_id()))
        except tk.TclError as exc:
            log.debug("Não foi possível aplicar click-through na lente: %s", exc)
            return False

    def _open_lens(self, status: MagnifierStatus) -> None:
        """Inicia a captura inicial da tela e animação fluida Ease-In."""
        if status.center is None:
            return

        self._cancel_animation()
        self._center = status.center
        cx, cy = self._center
        self._diameter = int(status.lens_radius_px * 2)

        sw, sh = self._screen
        if status.window_pos is not None:
            self._win_x, self._win_y = status.window_pos
        else:
            self._win_x = max(0, min(sw - self._diameter, int(cx - self._diameter // 2)))
            self._win_y = max(0, min(sh - self._diameter, int(cy - self._diameter // 2)))

        # Sem exclusão de captura pelo SO, oculta eventual anel de CHARGING antes de capturar
        if not self._capture_excluded:
            self._win.withdraw()
            self._win.update_idletasks()

        # Captura inicial do ROI na tela real ANTES de exibir a lente
        self._capture_and_update_texture(status)

        self._win.geometry(
            f"{self._diameter}x{self._diameter}+{self._win_x}+{self._win_y}"
        )
        self._win.deiconify()
        self._win.lift()
        self._click_through = self._apply_click_through()

        self._is_opening = True
        self._is_closing = False
        self._is_fully_open = False

        duration = max(50, self._s.ease_duration_ms)
        total_steps = max(6, duration // 16)
        self._step_ease_in(0, total_steps)

    def _capture_and_update_texture(self, status: MagnifierStatus) -> None:
        """Captura um frame da tela real centrada na ROI e cria a máscara circular."""
        ref = status.roi_center if status.roi_center is not None else status.center
        if ref is None:
            return

        ref_x, ref_y = ref
        zoom = max(1.0, float(status.zoom_factor))
        roi_size = max(32, int(round(self._diameter / zoom)))

        try:
            roi_rgb = self._capture.capture_roi(
                int(math.floor(ref_x)), int(math.floor(ref_y)), roi_size, roi_size, self._screen
            )
            roi_img = Image.fromarray(roi_rgb).resize(
                (self._diameter, self._diameter), Image.BILINEAR
            )
            mask = Image.new("L", (self._diameter, self._diameter), 0)
            draw = ImageDraw.Draw(mask)
            draw.ellipse((0, 0, self._diameter, self._diameter), fill=255)

            roi_rgba = roi_img.convert("RGBA")
            roi_rgba.putalpha(mask)
            self._cached_roi_rgba = roi_rgba
            self._full_photo = ImageTk.PhotoImage(roi_rgba)
            self._base_image_drawn = False
        except Exception as exc:
            log.debug("Erro ao capturar textura da tela: %s", exc)

    def _start_live_refresh(self) -> None:
        """Inicia o loop assíncrono de Live Viewport (10 FPS) apenas com exclusão de captura ativa."""
        self._cancel_live_refresh()
        if not self._capture_excluded:
            return
        hz = getattr(self._s, "live_refresh_hz", 10.0)
        if hz <= 0:
            return
        interval_ms = max(50, int(1000.0 / hz))
        self._live_job = self._root.after(interval_ms, self._on_live_refresh_tick, interval_ms)

    def _cancel_live_refresh(self) -> None:
        if self._live_job is not None:
            try:
                self._root.after_cancel(self._live_job)
            except tk.TclError as exc:
                log.debug("Falha ao cancelar live refresh da lente: %s", exc)
            self._live_job = None

    def _on_live_refresh_tick(self, interval_ms: int) -> None:
        self._live_job = None
        if not self._capture_excluded or not self._is_fully_open or self._active_status is None:
            return
        if self._active_status.state is MagnifierState.ACTIVE:
            self._capture_and_update_texture(self._active_status)
            self._redraw_active(self._active_status)
            self._live_job = self._root.after(interval_ms, self._on_live_refresh_tick, interval_ms)

    def _step_ease_in(self, step: int, total_steps: int) -> None:
        if not self._is_opening or self._cached_roi_rgba is None:
            return

        t = (step + 1) / total_steps
        scale = ease_in_cubic(t)

        self._render_lens_frame(scale)

        if step + 1 < total_steps:
            self._anim_job = self._root.after(
                16, self._step_ease_in, step + 1, total_steps
            )
        else:
            self._is_opening = False
            self._is_fully_open = True
            self._anim_job = None
            self._start_live_refresh()
            if self._active_status is not None:
                self._redraw_active(self._active_status)

    def _start_ease_out(self) -> None:
        """Inicia animação suave Ease-Out de fechamento."""
        self._cancel_live_refresh()
        if self._is_closing or self._cached_roi_rgba is None:
            self.hide()
            return

        self._cancel_animation()
        self._is_opening = False
        self._is_fully_open = False
        self._is_closing = True

        duration = max(50, self._s.ease_duration_ms)
        total_steps = max(6, duration // 16)
        self._step_ease_out(0, total_steps)

    def _step_ease_out(self, step: int, total_steps: int) -> None:
        if not self._is_closing or self._cached_roi_rgba is None:
            self.hide()
            return

        t = (step + 1) / total_steps
        scale = ease_out_cubic(t)

        if scale <= 0.05 or step + 1 >= total_steps:
            self.hide()
            return

        self._render_lens_frame(scale)
        self._anim_job = self._root.after(
            16, self._step_ease_out, step + 1, total_steps
        )

    def _render_lens_frame(self, scale: float) -> None:
        """Renderiza o frame base da lente escalado pelo fator de animação."""
        if self._cached_roi_rgba is None:
            return
        diameter = self._diameter
        scaled_d = max(10, int(round(diameter * scale)))
        if abs(scale - 1.0) <= 1e-3 and self._full_photo is not None:
            self._current_photo = self._full_photo
            offset = 0
        else:
            scaled_img = self._cached_roi_rgba.resize((scaled_d, scaled_d), Image.BILINEAR)
            self._current_photo = ImageTk.PhotoImage(scaled_img)
            offset = (diameter - scaled_d) // 2

        self._canvas.delete("all")
        self._canvas.create_image(offset, offset, anchor="nw", image=self._current_photo, tags=("base",))
        self._canvas.create_oval(
            offset + 1,
            offset + 1,
            offset + scaled_d - 1,
            offset + scaled_d - 1,
            outline=theme.ACCENT,
            width=3,
            tags=("base",),
        )
        if scale > 0.8:
            mid = diameter // 2
            self._canvas.create_line(mid - 6, mid, mid + 6, mid, fill="#ffffff", width=1, tags=("base",))
            self._canvas.create_line(mid, mid - 6, mid, mid + 6, fill="#ffffff", width=1, tags=("base",))
            self._canvas.create_text(mid, 18, text="✕", fill="#90caf9", font=("Segoe UI", 9, "bold"), tags=("base",))
        self._base_image_drawn = abs(scale - 1.0) <= 1e-3

    def _draw_target_label(self, name: str) -> None:
        label = name.strip()
        if not label:
            return
        if len(label) > 28:
            label = label[:27] + "…"
        mid = self._diameter // 2
        y_center = self._diameter - 34
        half_w = max(46, min(self._diameter // 2 - 24, len(label) * 4 + 14))
        self._canvas.create_rectangle(
            mid - half_w,
            y_center - 11,
            mid + half_w,
            y_center + 11,
            fill="#0d1b2a",
            outline=AIM_PROGRESS_COLOR,
            width=1,
            tags=("overlay",),
        )
        self._canvas.create_text(
            mid,
            y_center,
            text=label,
            fill="#ffffff",
            font=("Segoe UI", 9, "bold"),
            tags=("overlay",),
        )

    def _draw_ui_targets(self, status: MagnifierStatus) -> None:
        if not status.targets:
            return
        snapped = status.snapped_target
        for target in status.targets:
            rect = project_rect_to_lens(target, status, self._diameter)
            if rect is None:
                continue
            is_snapped = snapped is not None and target == snapped
            self._canvas.create_rectangle(
                *rect,
                outline=AIM_PROGRESS_COLOR if is_snapped else "#4fc3f7",
                width=3 if is_snapped else 1,
                dash=() if is_snapped else (4, 3),
                tags=("overlay",),
            )
        if snapped is not None:
            self._draw_target_label(snapped.name)

    def _draw_reticle(self, status: MagnifierStatus) -> None:
        pos = compute_lens_reticle_pos(status, self._diameter)
        if pos is None:
            return
        lx, ly = pos
        if status.aim_progress > 0.0:
            aim_r = 16
            extent = max(1.0, min(359.0, status.aim_progress * 359.0))
            self._canvas.create_arc(
                lx - aim_r, ly - aim_r, lx + aim_r, ly + aim_r,
                start=90, extent=-extent, outline=AIM_PROGRESS_COLOR,
                style="arc", width=3, tags=("overlay",),
            )
        is_snapped = status.snapped_target is not None
        r_dot = 5 if is_snapped else 4
        self._canvas.create_oval(
            lx - r_dot, ly - r_dot, lx + r_dot, ly + r_dot,
            outline="#ffffff",
            fill=AIM_PROGRESS_COLOR if (is_snapped or status.aim_progress >= 0.8) else theme.ACCENT,
            width=1,
            tags=("overlay",),
        )

    def _redraw_active(self, status: MagnifierStatus) -> None:
        """Atualiza apenas a camada de overlay quando o snapshot base já estiver em cache."""
        if not self._is_fully_open or self._cached_roi_rgba is None:
            return
        if not self._base_image_drawn:
            self._render_lens_frame(1.0)
        else:
            self._canvas.delete("overlay")
        self._draw_ui_targets(status)
        self._draw_reticle(status)

    def _cancel_animation(self) -> None:
        if self._anim_job is not None:
            try:
                self._root.after_cancel(self._anim_job)
            except tk.TclError as exc:
                log.debug("Falha ao cancelar animação da lente: %s", exc)
            self._anim_job = None
        self._cancel_live_refresh()

    def dismiss(self) -> None:
        """Fecha a lente suavemente com animação Ease-Out."""
        self._start_ease_out()

    def hide(self) -> None:
        """Oculta imediatamente o overlay e reseta o estado da animação."""
        self._cancel_animation()
        self._is_opening = False
        self._is_closing = False
        self._is_fully_open = False
        self._cached_roi_rgba = None
        self._current_photo = None
        self._full_photo = None
        self._base_image_drawn = False
        self._active_status = None
        self._canvas.delete("all")
        self._win.withdraw()
