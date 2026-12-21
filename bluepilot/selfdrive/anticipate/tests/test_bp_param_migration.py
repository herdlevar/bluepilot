"""Regression tests for BluePilot 6.0 -> 7.1 param migration & params_keys.h safety contracts.

Prevents silent lateral/power/anticipate param drift across BluePilot merges:
  1. All Maverick Anticipate, SmartPower, and MaverickPowerStatus keys exist in params_keys.h.
  2. AnticipateShadowMode defaults to safe Shadow Mode ("1") in params_keys.h.
  3. _migrate_bp_lateral_scheme_params migrates BP 6.0 keys cleanly, NEVER clobbers user-tuned
     _curv/_ang keys on re-run, and NEVER mutates FordPrefLateralControl.
"""
from __future__ import annotations

import ast
from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parents[4]
PARAMS_KEYS_H = REPO_ROOT / "openpilot" / "common" / "params_keys.h"
PARAMS_MIGRATION_PY = REPO_ROOT / "openpilot" / "sunnypilot" / "system" / "params_migration.py"


def _parse_params_keys_h() -> dict[str, str]:
  """Return map of param_name -> declaration line from openpilot/common/params_keys.h."""
  txt = PARAMS_KEYS_H.read_text(encoding="utf-8")
  keys: dict[str, str] = {}
  for line in txt.splitlines():
    m = re.match(r'\s*\{"([^"]+)",\s*\{([^}]*)\}(?:,\s*(.*))?\},?', line)
    if m:
      keys[m.group(1)] = line.strip()
  return keys


def _load_bp_lateral_migration_fn():
  """Load _BP_LATERAL_SCHEME_PARAM_RENAMES and _migrate_bp_lateral_scheme_params without openpilot C deps."""
  src = PARAMS_MIGRATION_PY.read_text(encoding="utf-8")
  tree = ast.parse(src, filename=str(PARAMS_MIGRATION_PY))

  class _DummyLog:
    def info(self, *_a, **_kw) -> None:
      pass

    def exception(self, *_a, **_kw) -> None:
      pass

  ns: dict = {"cloudlog": _DummyLog()}
  wanted = {
    "BP_LATERAL_SCHEME_PARAMS_MIGRATION_VERSION",
    "_BP_LATERAL_SCHEME_PARAM_RENAMES",
    "_migrate_bp_lateral_scheme_params",
  }
  for node in tree.body:
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in wanted:
      exec(compile(ast.Module(body=[node], type_ignores=[]), str(PARAMS_MIGRATION_PY), "exec"), ns)
    elif isinstance(node, ast.Assign):
      names = {t.id for t in node.targets if isinstance(t, ast.Name)}
      if names & wanted:
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(PARAMS_MIGRATION_PY), "exec"), ns)
    elif isinstance(node, ast.FunctionDef) and node.name in wanted:
      exec(compile(ast.Module(body=[node], type_ignores=[]), str(PARAMS_MIGRATION_PY), "exec"), ns)
  return (
    ns["BP_LATERAL_SCHEME_PARAMS_MIGRATION_VERSION"],
    ns["_BP_LATERAL_SCHEME_PARAM_RENAMES"],
    ns["_migrate_bp_lateral_scheme_params"],
  )


class _FakeParams:
  def __init__(self, initial: dict | None = None, defaults: dict | None = None) -> None:
    self.store: dict = dict(initial or {})
    self.defaults: dict = dict(defaults or {})

  def get(self, key: str, return_default: bool = False):
    if key in self.store:
      return self.store[key]
    if return_default:
      return self.defaults.get(key)
    return None

  def put(self, key: str, value, block: bool = False) -> None:
    self.store[key] = value


class TestBluePilotParamMigration(unittest.TestCase):
  def test_required_maverick_and_power_keys_present_in_params_keys_h(self) -> None:
    keys = _parse_params_keys_h()
    required = (
      "MaverickSmartPower",
      "MaverickPowerStatus",
      "MaverickDevStayAwake",
      "AnticipateEnabled",
      "AnticipateShadowMode",
      "AnticipateVisionPhase",
      "AnticipateWeatherMode",
      "AnticipateSpeedLimitMode",
      "AnticipateSpeedLimitOffsetMph",
      "AnticipateGreenChimeEnabled",
      "AnticipateHudEnabled",
      "FordPrefLateralControl",
      "BPLateralSchemeParamsMigratedV1",
    )
    for k in required:
      self.assertIn(k, keys, msg=f"Missing required param key {k!r} in params_keys.h")

    # Safety contract: MaverickPowerStatus must clear on manager start and be JSON
    self.assertIn("CLEAR_ON_MANAGER_START", keys["MaverickPowerStatus"])
    self.assertIn("JSON", keys["MaverickPowerStatus"])

    # Safety contract: AnticipateShadowMode must default to ON ("1") so fresh boots are Shadow Mode
    self.assertIn('"1"', keys["AnticipateShadowMode"])

    # Safety contract: BPLateralSchemeParamsMigratedV1 must be STRING (not BOOL, which broke re-seeding)
    self.assertIn("STRING", keys["BPLateralSchemeParamsMigratedV1"])

  def test_every_bp_migration_rename_pair_declared_in_params_keys_h(self) -> None:
    keys = _parse_params_keys_h()
    _, renames, _ = _load_bp_lateral_migration_fn()
    self.assertGreater(len(renames), 5)
    for old_key, new_key in renames:
      self.assertIn(old_key, keys, msg=f"Old migration source key {old_key!r} missing from params_keys.h")
      self.assertIn(new_key, keys, msg=f"New migration target key {new_key!r} missing from params_keys.h")

  def test_bp60_to_bp71_lateral_migration_preserves_values_and_is_idempotent(self) -> None:
    version, renames, migrate_fn = _load_bp_lateral_migration_fn()

    # Exact baseline values observed in Jared's real BP 6.0 Maverick rlogs
    bp60_initial = {
      "enable_lane_full_mode": False,
      "LC_PID_gain_UI": 3.0,
      "pc_blend_ratio_high_C_UI": 0.4,
      "pc_blend_ratio_low_C_UI": 0.4,
      "FordPrefLateralControl": 1,  # User chose Angle mode; migration must NOT touch this
      "AnticipateShadowMode": True,
      "MaverickSmartPower": True,
    }
    defaults = {old_k: 0 for old_k, _ in renames}
    params = _FakeParams(initial=bp60_initial, defaults=defaults)

    migrate_fn(params)
    self.assertEqual(params.get("BPLateralSchemeParamsMigratedV1"), version)
    self.assertEqual(params.get("enable_lane_full_mode_curv"), False)
    self.assertEqual(params.get("LC_PID_gain_UI_curv"), 3.0)
    self.assertEqual(params.get("pc_blend_ratio_high_C_UI_curv"), 0.4)
    self.assertEqual(params.get("FordPrefLateralControl"), 1)
    self.assertTrue(params.get("AnticipateShadowMode"))
    self.assertTrue(params.get("MaverickSmartPower"))

    # User tunes LC_PID_gain_UI_curv to 2.5; re-running migration (even if marker cleared) MUST NOT clobber
    params.put("LC_PID_gain_UI_curv", 2.5)
    params.store.pop("BPLateralSchemeParamsMigratedV1")
    migrate_fn(params)
    self.assertEqual(params.get("LC_PID_gain_UI_curv"), 2.5)
    self.assertEqual(params.get("BPLateralSchemeParamsMigratedV1"), version)


if __name__ == "__main__":
  unittest.main()
