"""Unit tests for the 50 ms PCM cruise cancel rising-edge grace window in controlsd.py."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

CONTROLSD_PATH = Path(__file__).resolve().parents[4] / "openpilot" / "selfdrive" / "controls" / "controlsd.py"


def _load_cancel_helper():
  """Load real Controls._should_cancel_cruise when openpilot deps exist, else compile from AST."""
  try:
    from openpilot.selfdrive.controls.controlsd import Controls, PCM_ENABLE_CANCEL_GRACE_FRAMES
    return Controls, int(PCM_ENABLE_CANCEL_GRACE_FRAMES), "direct"
  except Exception:
    src = CONTROLSD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(CONTROLSD_PATH))
    grace_val = None
    method_node = None
    for node in tree.body:
      if isinstance(node, ast.Assign):
        for target in node.targets:
          if isinstance(target, ast.Name) and target.id == "PCM_ENABLE_CANCEL_GRACE_FRAMES":
            grace_val = ast.literal_eval(node.value)
      if isinstance(node, ast.ClassDef) and node.name == "Controls":
        for item in node.body:
          if isinstance(item, ast.FunctionDef) and item.name == "_should_cancel_cruise":
            method_node = item
    if grace_val is None or method_node is None:
      raise AssertionError("PCM_ENABLE_CANCEL_GRACE_FRAMES or Controls._should_cancel_cruise missing")
    ns: dict[str, object] = {"PCM_ENABLE_CANCEL_GRACE_FRAMES": grace_val}
    mod = ast.Module(body=[method_node], type_ignores=[])
    exec(compile(mod, str(CONTROLSD_PATH), "exec"), ns)

    class _StubControls:
      _should_cancel_cruise = ns["_should_cancel_cruise"]

    return _StubControls, int(grace_val), "ast"


ControlsCls, GRACE_FRAMES, LOAD_MODE = _load_cancel_helper()


def _make_controls(pcm_cruise: bool = True):
  c = ControlsCls.__new__(ControlsCls)
  c.CP = SimpleNamespace(pcmCruise=pcm_cruise)
  c.prev_pcm_cruise_enabled = False
  c.pcm_enable_grace_frames = 0
  return c


class TestControlsdCancelGrace(unittest.TestCase):
  def test_grace_constant_and_publish_hook(self) -> None:
    self.assertEqual(GRACE_FRAMES, 5)
    src = CONTROLSD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(CONTROLSD_PATH))
    found_call = False
    for node in tree.body:
      if isinstance(node, ast.ClassDef) and node.name == "Controls":
        for item in node.body:
          if isinstance(item, ast.FunctionDef) and item.name == "publish":
            for sub in ast.walk(item):
              if isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                  if (
                    isinstance(tgt, ast.Attribute)
                    and tgt.attr == "cancel"
                    and isinstance(tgt.value, ast.Attribute)
                    and tgt.value.attr == "cruiseControl"
                    and isinstance(sub.value, ast.Call)
                    and isinstance(sub.value.func, ast.Attribute)
                    and sub.value.func.attr == "_should_cancel_cruise"
                  ):
                    found_call = True
    self.assertTrue(found_call, "Controls.publish must compute CC.cruiseControl.cancel via _should_cancel_cruise")

  def test_rising_edge_suppresses_cancel_during_skew_and_engages(self) -> None:
    # Replays exact 00000384 seg 15 (t=933.03) and seg 7 (t=458.13) 10-18 ms skew:
    # Frame 0: idle (c_en=False, cc_en=False)
    # Frame 1: CS.cruiseState.enabled flips True while selfdriveState.enabled is still False
    # Frame 2: selfdriveState.enabled flips True -> CC.enabled=True
    c = _make_controls(pcm_cruise=True)
    self.assertFalse(c._should_cancel_cruise(False, False, True, False))
    # Frame 1 (+0 ms): race window, must NOT cancel
    self.assertFalse(c._should_cancel_cruise(True, False, True, False))
    # Frame 2 (+10 ms): selfdrived catches up, must NOT cancel
    self.assertFalse(c._should_cancel_cruise(True, True, True, False))
    # Frame 3 (+20 ms): steady enabled
    self.assertFalse(c._should_cancel_cruise(True, True, True, False))

  def test_rising_edge_timeout_fires_cancel_after_grace(self) -> None:
    # If selfdrived never enables, fail-safe cancels after exactly 50 ms (frame 6 = 5 grace ticks + 1).
    c = _make_controls(pcm_cruise=True)
    self.assertFalse(c._should_cancel_cruise(False, False, True, False))
    # 1 rising edge (grace=5) + 5 subsequent ticks (4, 3, 2, 1, 0)
    results = [c._should_cancel_cruise(True, False, True, False) for _ in range(7)]
    self.assertEqual(results, [False, False, False, False, False, True, True])

  def test_not_engageable_cancels_immediately(self) -> None:
    c = _make_controls(pcm_cruise=True)
    self.assertFalse(c._should_cancel_cruise(False, False, False, False))
    # NO_ENTRY (e.g. door/seatbelt/reverse): cancel on frame 1 (0 ms delay)
    self.assertTrue(c._should_cancel_cruise(True, False, False, False))

  def test_brake_pressed_cancels_immediately_on_edge_and_mid_grace(self) -> None:
    # On rising edge
    c1 = _make_controls(pcm_cruise=True)
    self.assertTrue(c1._should_cancel_cruise(True, False, True, True))
    # Mid-grace
    c2 = _make_controls(pcm_cruise=True)
    self.assertFalse(c2._should_cancel_cruise(True, False, True, False))
    self.assertFalse(c2._should_cancel_cruise(True, False, True, False))
    self.assertTrue(c2._should_cancel_cruise(True, False, True, True))

  def test_mid_drive_disengage_cancels_immediately(self) -> None:
    c = _make_controls(pcm_cruise=True)
    self.assertFalse(c._should_cancel_cruise(True, True, True, False))
    # cc_enabled drops True -> False while cruise_enabled stays True -> 0 ms cancel
    self.assertTrue(c._should_cancel_cruise(True, False, True, False))

  def test_non_pcm_cruise_always_cancels_immediately(self) -> None:
    c = _make_controls(pcm_cruise=False)
    self.assertFalse(c._should_cancel_cruise(False, False, True, False))
    self.assertTrue(c._should_cancel_cruise(True, False, True, False))
    self.assertTrue(c._should_cancel_cruise(True, True, True, False))

  def test_rapid_repress_rearms_grace_window(self) -> None:
    c = _make_controls(pcm_cruise=True)
    # First press times out and cancels
    for _ in range(6):
      c._should_cancel_cruise(True, False, True, False)
    self.assertTrue(c._should_cancel_cruise(True, False, True, False))
    # Release
    self.assertFalse(c._should_cancel_cruise(False, False, True, False))
    # Second press re-arms full 5-frame grace window
    self.assertFalse(c._should_cancel_cruise(True, False, True, False))
    self.assertFalse(c._should_cancel_cruise(True, True, True, False))


if __name__ == "__main__":
  unittest.main()
