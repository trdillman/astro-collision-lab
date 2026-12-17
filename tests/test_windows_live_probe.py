import ctypes
import runpy
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

PROBE = Path(__file__).with_name("validation") / "windows_live_100k_probe.py"


@pytest.fixture
def probe(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "bpy", SimpleNamespace(app=SimpleNamespace(timers=SimpleNamespace(register=Mock()))))
    monkeypatch.setattr(sys, "argv", [str(PROBE), "--", "--mode", "GALAXY", "--module", "test_addon",
                                      "--report", str(tmp_path / "report.json")])
    monkeypatch.setattr(threading, "Thread", Mock())
    return runpy.run_path(str(PROBE))


def test_trace_preserves_presentation_signatures_and_counts_fresh_revisions(probe):
    class LegacyController:
        presented_revision = -1

        def advance(self):
            pass

        def on_presented(self, revision, count, draw_start, packed, finished):
            if revision > self.presented_revision:
                self.presented_revision = revision

    class WindowController(LegacyController):
        def on_presented(self, revision, count, draw_start, packed, finished, window=None):
            super().on_presented(revision, count, draw_start, packed, finished)
            return window

    current = WindowController()
    window = object()
    probe["start_main_trace"](current)
    assert current.on_presented(1, 800_000, 0.0, 0.01, 0.02, window) is window
    assert current.on_presented(2, 800_000, 0.1, 0.11, 0.12, window=window) is window
    current.on_presented(2, 800_000, 0.2, 0.21, 0.22, window)
    current.on_presented(1, 800_000, 0.3, 0.31, 0.32, window)

    legacy = LegacyController()
    probe["start_main_trace"](legacy)
    legacy.on_presented(3, 800_000, 0.4, 0.41, 0.42)
    assert probe["TRACE"]["events"] == [("present", 1, 0.02), ("present", 2, 0.12), ("present", 3, 0.42)]


def test_missing_foreground_window_is_unknown(probe, monkeypatch):
    user32 = SimpleNamespace(GetForegroundWindow=Mock(return_value=None), GetWindowThreadProcessId=Mock())
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=user32, ntdll=Mock()), raising=False)

    probe["sample_environment"](17)

    user32.GetWindowThreadProcessId.assert_not_called()
    assert probe["ENV_SAMPLES"][0]["foreground_pid"] is None
    assert probe["ENV_SAMPLES"][0]["foreground_is_blender"] is None
