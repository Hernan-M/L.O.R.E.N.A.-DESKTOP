"""Descoberta assíncrona de alvos clicáveis via Windows UI Automation (stdlib ctypes)."""
from __future__ import annotations

import ctypes
import logging
import sys
import threading
import uuid
from typing import Any, Callable, Protocol

from lorena.domain.models import UITarget

log = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"
COINIT_MULTITHREADED = 0x0
CLSCTX_INPROC_SERVER = 0x1
S_OK = 0
S_FALSE = 1
GRID_SAMPLES = 6
MAX_PROMOTE_STEPS = 2
MIN_TARGET_PX = 8
MAX_TARGET_W = 420
MAX_TARGET_H = 200

CLSID_CUI_AUTOMATION = "{FF48DBA4-60EF-4201-AA87-54103EEF594E}"
IID_IUI_AUTOMATION = "{30CBE57D-D9D0-452A-AB13-7AC5AC4825EE}"

VT_RELEASE = 2
VT_GET_PARENT = 3
VT_ELEMENT_FROM_POINT = 7
VT_CONTROL_VIEW_WALKER = 14
VT_CONTROL_TYPE = 21
VT_NAME = 23
VT_IS_ENABLED = 28
VT_IS_OFFSCREEN = 38
VT_BOUNDING_RECT = 43

INTERACTIVE_CONTROL_TYPES: dict[int, str] = {
    50000: "button",
    50002: "checkbox",
    50003: "combobox",
    50004: "edit",
    50005: "hyperlink",
    50007: "listitem",
    50011: "menuitem",
    50013: "radiobutton",
    50015: "slider",
    50019: "tabitem",
    50024: "treeitem",
    50029: "dataitem",
    50031: "splitbutton",
}

Rect = tuple[int, int, int, int]
ScanCallback = Callable[[tuple[UITarget, ...]], None]


class UITargetProvider(Protocol):
    def query_roi(self, rect: Rect) -> tuple[UITarget, ...]: ...


class NullTargetProvider:
    """Provider inerte usado em testes unitários e plataformas sem UI Automation."""

    def query_roi(self, rect: Rect) -> tuple[UITarget, ...]:
        del rect
        return ()


if IS_WINDOWS:
    from ctypes import POINTER, WINFUNCTYPE, byref, c_int, c_long, c_void_p, wintypes

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

        @classmethod
        def from_str(cls, raw_guid: str) -> "_GUID":
            return cls.from_buffer_copy(uuid.UUID(raw_guid).bytes_le)


def _vtable_fn(com_ptr: Any, index: int, restype: Any, argtypes: tuple[Any, ...]) -> Any:
    vtable = ctypes.cast(ctypes.cast(com_ptr, POINTER(c_void_p))[0], POINTER(c_void_p))
    return WINFUNCTYPE(restype, c_void_p, *argtypes)(vtable[index])


def _com_release(com_ptr: Any) -> None:
    if com_ptr and com_ptr.value:
        _vtable_fn(com_ptr, VT_RELEASE, wintypes.ULONG, ())(com_ptr)


def _grid_points(rect: Rect, steps: int = GRID_SAMPLES) -> list[tuple[int, int]]:
    left, top, right, bottom = rect
    width = max(1, right - left)
    height = max(1, bottom - top)
    count = max(2, steps)
    xs = [left + int((i + 0.5) * width / count) for i in range(count)]
    ys = [top + int((j + 0.5) * height / count) for j in range(count)]
    return [(x, y) for x in xs for y in ys]


def _load_ole_apis() -> tuple[Any, Any]:
    ole32 = ctypes.WinDLL("ole32")
    oleaut32 = ctypes.WinDLL("oleaut32")
    ole32.CoInitializeEx.argtypes = (c_void_p, wintypes.DWORD)
    ole32.CoInitializeEx.restype = c_long
    ole32.CoUninitialize.argtypes = ()
    ole32.CoUninitialize.restype = None
    ole32.CoCreateInstance.argtypes = (
        POINTER(_GUID), c_void_p, wintypes.DWORD, POINTER(_GUID), POINTER(c_void_p)
    )
    ole32.CoCreateInstance.restype = c_long
    oleaut32.SysFreeString.argtypes = (c_void_p,)
    oleaut32.SysFreeString.restype = None
    return ole32, oleaut32


class Win32UIATargetProvider:
    """Consulta elementos interativos via COM ``IUIAutomation`` sem dependências externas."""

    def __init__(self) -> None:
        self._thread_state = threading.local()

    def _init_thread_com(self) -> tuple[Any, Any]:
        ole32 = getattr(self._thread_state, "ole32", None)
        oleaut32 = getattr(self._thread_state, "oleaut32", None)
        if ole32 is None or oleaut32 is None:
            ole32, oleaut32 = _load_ole_apis()
            self._thread_state.ole32 = ole32
            self._thread_state.oleaut32 = oleaut32
        if not getattr(self._thread_state, "com_initialized", False):
            hr_init = int(ole32.CoInitializeEx(None, COINIT_MULTITHREADED))
            self._thread_state.com_initialized = hr_init in (S_OK, S_FALSE)
        return ole32, oleaut32

    def _ensure_uia(self) -> Any:
        uia = getattr(self._thread_state, "uia", None)
        if uia is not None and uia.value:
            return uia
        ole32, _ = self._init_thread_com()
        clsid = _GUID.from_str(CLSID_CUI_AUTOMATION)
        iid = _GUID.from_str(IID_IUI_AUTOMATION)
        uia = c_void_p()
        hr = int(ole32.CoCreateInstance(byref(clsid), None, CLSCTX_INPROC_SERVER, byref(iid), byref(uia)))
        if hr != S_OK or not uia.value:
            log.debug("CoCreateInstance(IUIAutomation) falhou: hr=0x%x", hr)
            return None
        self._thread_state.uia = uia
        return uia

    def _read_control_type(self, element: Any) -> int:
        control_id = c_int(0)
        hr = int(_vtable_fn(element, VT_CONTROL_TYPE, c_long, (POINTER(c_int),))(element, byref(control_id)))
        return int(control_id.value) if hr == S_OK else 0

    def _read_name(self, element: Any) -> str:
        name_ptr = c_void_p()
        hr = int(_vtable_fn(element, VT_NAME, c_long, (POINTER(c_void_p),))(element, byref(name_ptr)))
        if hr != S_OK or not name_ptr.value:
            return ""
        try:
            return str(ctypes.wstring_at(name_ptr.value)).strip()
        finally:
            self._thread_state.oleaut32.SysFreeString(name_ptr)

    def _read_bounds_if_active(self, element: Any) -> Rect | None:
        enabled = wintypes.BOOL(0)
        offscreen = wintypes.BOOL(0)
        bounds = wintypes.RECT()
        hr_en = int(_vtable_fn(element, VT_IS_ENABLED, c_long, (POINTER(wintypes.BOOL),))(element, byref(enabled)))
        hr_off = int(_vtable_fn(element, VT_IS_OFFSCREEN, c_long, (POINTER(wintypes.BOOL),))(element, byref(offscreen)))
        hr_rect = int(_vtable_fn(element, VT_BOUNDING_RECT, c_long, (POINTER(wintypes.RECT),))(element, byref(bounds)))
        if hr_en != S_OK or hr_off != S_OK or hr_rect != S_OK:
            return None
        if not enabled.value or offscreen.value:
            return None
        width = bounds.right - bounds.left
        height = bounds.bottom - bounds.top
        if width < MIN_TARGET_PX or height < MIN_TARGET_PX or width > MAX_TARGET_W or height > MAX_TARGET_H:
            return None
        return (int(bounds.left), int(bounds.top), int(bounds.right), int(bounds.bottom))

    def _element_to_target(self, element: Any) -> UITarget | None:
        control_name = INTERACTIVE_CONTROL_TYPES.get(self._read_control_type(element))
        if control_name is None:
            return None
        bounds = self._read_bounds_if_active(element)
        if bounds is None:
            return None
        return UITarget(*bounds, name=self._read_name(element), control_type=control_name)

    def _promote_interactive(self, walker: Any, element: Any) -> UITarget | None:
        current = element
        owned: Any = None
        try:
            for step in range(MAX_PROMOTE_STEPS + 1):
                target = self._element_to_target(current)
                if target is not None or step == MAX_PROMOTE_STEPS:
                    return target
                parent = c_void_p()
                hr = int(_vtable_fn(walker, VT_GET_PARENT, c_long, (c_void_p, POINTER(c_void_p)))(
                    walker, current, byref(parent)
                ))
                _com_release(owned)
                owned = None
                if hr != S_OK or not parent.value:
                    return None
                current = parent
                owned = parent
            return None
        finally:
            _com_release(owned)

    def _inspect_point(self, uia: Any, walker: Any, point: tuple[int, int]) -> UITarget | None:
        element = c_void_p()
        hr = int(_vtable_fn(uia, VT_ELEMENT_FROM_POINT, c_long, (wintypes.POINT, POINTER(c_void_p)))(
            uia, wintypes.POINT(point[0], point[1]), byref(element)
        ))
        if hr != S_OK or not element.value:
            return None
        try:
            return self._promote_interactive(walker, element)
        finally:
            _com_release(element)

    def query_roi(self, rect: Rect) -> tuple[UITarget, ...]:
        """Retorna alvos clicáveis únicos dentro de ``rect`` (left, top, right, bottom)."""
        if not IS_WINDOWS:
            return ()
        uia = self._ensure_uia()
        if uia is None:
            return ()
        walker = c_void_p()
        hr = int(_vtable_fn(uia, VT_CONTROL_VIEW_WALKER, c_long, (POINTER(c_void_p),))(uia, byref(walker)))
        if hr != S_OK or not walker.value:
            return ()
        found: dict[Rect, UITarget] = {}
        try:
            for point in _grid_points(rect):
                target = self._inspect_point(uia, walker, point)
                if target is not None:
                    found.setdefault((target.left, target.top, target.right, target.bottom), target)
        finally:
            _com_release(walker)
        return tuple(found.values())

    def close(self) -> None:
        """Libera a instância COM e encerra o apartamento MTA da thread atual."""
        uia = getattr(self._thread_state, "uia", None)
        if uia is not None:
            _com_release(uia)
            self._thread_state.uia = None
        if getattr(self._thread_state, "com_initialized", False):
            self._thread_state.ole32.CoUninitialize()
            self._thread_state.com_initialized = False


class AsyncTargetScanner:
    """Executa consultas UIA em thread daemon isolada sem bloquear visão ou UI."""

    def __init__(self, provider: UITargetProvider) -> None:
        self._provider = provider
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._generation = 0
        self._pending: tuple[int, Rect, ScanCallback] | None = None
        self._thread: threading.Thread | None = None

    def _ensure_started(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._worker, name="uia-scanner", daemon=True)
            self._thread.start()

    def request(self, rect: Rect, callback: ScanCallback) -> int:
        """Agenda leitura assíncrona da ROI e invalida qualquer requisição anterior."""
        with self._lock:
            self._generation += 1
            generation = self._generation
            self._pending = (generation, rect, callback)
        self._ensure_started()
        self._wake.set()
        return generation

    def cancel(self) -> None:
        """Descarta requisições pendentes e resultados ainda em voo."""
        with self._lock:
            self._generation += 1
            self._pending = None

    def close(self) -> None:
        """Encerra a thread do scanner e libera recursos do provider."""
        self.cancel()
        self._stop.set()
        self._wake.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
        self._thread = None

    def _deliver_if_current(self, generation: int, targets: tuple[UITarget, ...], callback: ScanCallback) -> None:
        with self._lock:
            if generation != self._generation or self._stop.is_set():
                return
        callback(targets)

    def _run_job(self, job: tuple[int, Rect, ScanCallback]) -> None:
        generation, rect, callback = job
        try:
            targets = self._provider.query_roi(rect)
        except Exception as exc:
            log.debug("Falha na consulta UI Automation da ROI %s: %s", rect, exc)
            targets = ()
        self._deliver_if_current(generation, targets, callback)

    def _worker(self) -> None:
        try:
            while not self._stop.is_set():
                self._wake.wait()
                self._wake.clear()
                if self._stop.is_set():
                    break
                with self._lock:
                    job = self._pending
                    self._pending = None
                if job is not None:
                    self._run_job(job)
        finally:
            close_fn = getattr(self._provider, "close", None)
            if callable(close_fn):
                close_fn()
