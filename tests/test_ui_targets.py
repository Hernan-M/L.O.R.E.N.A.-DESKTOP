"""Testes unitários e de concorrência para UITarget, AsyncTargetScanner e Win32 click-through."""
from __future__ import annotations

import threading

import pytest

from lorena.domain.models import UITarget
from lorena.infra import platform
from lorena.infra.ui_targets import AsyncTargetScanner, NullTargetProvider


@pytest.mark.unit
def test_ui_target_geometry_and_immutability():
    target = UITarget(left=100, top=200, right=160, bottom=240, name="OK", control_type="button")
    assert target.width == 60
    assert target.height == 40
    assert target.center == (pytest.approx(130.0), pytest.approx(220.0))
    assert target.contains(130.0, 220.0)
    assert not target.contains(90.0, 220.0)
    assert target.distance_to_point(130.0, 220.0) == pytest.approx(0.0)
    assert target.distance_to_point(90.0, 220.0) == pytest.approx(10.0)
    assert target.distance_to_point(163.0, 244.0) == pytest.approx(5.0)
    with pytest.raises(AttributeError):
        target.name = "Outro"  # type: ignore[misc]


@pytest.mark.unit
def test_null_target_provider_returns_empty_tuple():
    assert NullTargetProvider().query_roi((0, 0, 200, 200)) == ()


@pytest.mark.unit
def test_enable_window_click_through_guards(monkeypatch):
    assert platform.enable_window_click_through(0) is False
    monkeypatch.setattr(platform, "IS_WINDOWS", False)
    assert platform.enable_window_click_through(1234) is False


@pytest.mark.integration
def test_async_target_scanner_delivers_and_closes_cleanly():
    delivered_event = threading.Event()
    received: list[tuple[UITarget, ...]] = []
    sample = UITarget(10, 20, 60, 50, "Salvar", "button")

    class _Provider:
        def query_roi(self, rect):
            del rect
            return (sample,)

    scanner = AsyncTargetScanner(_Provider())
    try:
        scanner.request((0, 0, 200, 200), lambda targets: (received.append(targets), delivered_event.set()))
        assert delivered_event.wait(timeout=2.0)
        assert received == [(sample,)]
    finally:
        scanner.close()
    assert scanner._thread is None


@pytest.mark.integration
def test_async_target_scanner_discards_stale_cancelled_result():
    entered = threading.Event()
    release = threading.Event()
    called = threading.Event()

    class _BlockingProvider:
        def query_roi(self, rect):
            del rect
            entered.set()
            release.wait(timeout=2.0)
            return (UITarget(0, 0, 20, 20, "Antigo", "button"),)

    scanner = AsyncTargetScanner(_BlockingProvider())
    try:
        scanner.request((0, 0, 100, 100), lambda _targets: called.set())
        assert entered.wait(timeout=2.0)
        scanner.cancel()
        release.set()
        assert not called.wait(timeout=0.1)
    finally:
        scanner.close()


@pytest.mark.integration
def test_async_target_scanner_handles_provider_exception():
    done = threading.Event()
    received: list[tuple[UITarget, ...]] = []

    class _BrokenProvider:
        def query_roi(self, rect):
            del rect
            raise RuntimeError("COM failure")

    scanner = AsyncTargetScanner(_BrokenProvider())
    try:
        scanner.request((0, 0, 100, 100), lambda targets: (received.append(targets), done.set()))
        assert done.wait(timeout=2.0)
        assert received == [()]
    finally:
        scanner.close()
