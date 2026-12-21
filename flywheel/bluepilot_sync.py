"""Weekly upstream BluePilot (`bp-current`) sync and isolated verification runner.

Uses an isolated `git worktree` under `cfg.worktrees_dir` so Jared's active working
tree is NEVER dirtied or modified. Creates staging branch `sync/bp-<version>`,
merges `origin/bp-current`, runs the full unit/integration test suite,
`.github/bluepilot_hooks.py`, and the 4-Gate synthetic replay bench, pushes the
staging branch to `herdlevar/bluepilot` ONLY when every check is green, and records
a structured review card in `FlywheelDB.sync_runs`.

SAFETY RULE: This module NEVER auto-deploys code to the comma four. It outputs a
copy-ready `maverick_ssh_tools.ps1 -Action Deploy` command for explicit human review.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any
import uuid

from flywheel.config import FlywheelConfig
from flywheel.storage import FlywheelDB, ensure_directories, utc_now_iso

logger = logging.getLogger("flywheel.bluepilot_sync")

CommandResult = tuple[int, str, str]
CommandRunner = Callable[[Sequence[str], Path, Mapping[str, str] | None], CommandResult]

DEFAULT_TEST_TARGETS: tuple[str, ...] = (
  "bluepilot/selfdrive/anticipate/tests",
  "bluepilot/system/hardware/tests",
  "bluepilot/tests/test_bluepilot_hooks.py",
  "openpilot/selfdrive/ui/bp/tests/test_anticipate_mici.py",
  "flywheel/tests",
)

OPTIONAL_OPENDBC_TEST_TARGETS: tuple[str, ...] = (
  "openpilot/sunnypilot/sunnylink/tests/test_ford_settings.py",
  "bluepilot/selfdrive/car/tests",
  "bluepilot/selfdrive/controls/tests",
)

OPTIONAL_PYRAY_TEST_TARGETS: tuple[str, ...] = (
  "openpilot/selfdrive/ui/bp/tests/test_lanefull_toggles.py",
)


@dataclass
class SyncRunResult:
  """Structured outcome of one upstream BluePilot sync & verification run."""

  run_id: str
  created_at: str
  upstream_ref: str
  upstream_sha: str
  upstream_version: str
  base_branch: str
  test_branch: str
  tests_passed: bool = False
  hooks_ok: bool = False
  gates_passed: bool = False
  pushed: bool = False
  status: str = "failed"
  conflicts: list[str] = field(default_factory=list)
  deploy_command: str = ""
  summary: dict[str, Any] = field(default_factory=dict)

  @property
  def all_green(self) -> bool:
    return self.tests_passed and self.hooks_ok and self.gates_passed and not self.conflicts

  def to_dict(self) -> dict[str, Any]:
    return {
      "run_id": self.run_id,
      "created_at": self.created_at,
      "upstream_ref": self.upstream_ref,
      "upstream_sha": self.upstream_sha,
      "upstream_version": self.upstream_version,
      "base_branch": self.base_branch,
      "test_branch": self.test_branch,
      "tests_passed": self.tests_passed,
      "hooks_ok": self.hooks_ok,
      "gates_passed": self.gates_passed,
      "all_green": self.all_green,
      "pushed": self.pushed,
      "status": self.status,
      "conflicts": list(self.conflicts),
      "deploy_command": self.deploy_command,
      "summary": dict(self.summary),
    }


def _default_command_runner(
  cmd: Sequence[str],
  cwd: Path,
  env: Mapping[str, str] | None = None,
) -> CommandResult:
  merged_env = dict(os.environ)
  if env:
    merged_env.update(env)
  proc = subprocess.run(
    list(cmd),
    cwd=str(cwd),
    env=merged_env,
    capture_output=True,
    text=True,
    check=False,
  )
  return int(proc.returncode), proc.stdout or "", proc.stderr or ""


def _sanitize_branch_token(raw: str) -> str:
  cleaned = re.sub(r"[^0-9A-Za-z._-]+", "-", raw.strip()).strip(".-")
  return cleaned or "unknown"


def _tail_lines(text: str, max_lines: int = 30) -> str:
  lines = [ln for ln in text.splitlines() if ln.strip()]
  return "\n".join(lines[-max_lines:])


def _run_git(
  runner: CommandRunner,
  cwd: Path,
  *args: str,
) -> CommandResult:
  return runner(["git", *args], cwd, None)


def _detect_upstream_version(runner: CommandRunner, repo_root: Path, upstream_ref: str, upstream_sha: str) -> str:
  rc, out, _ = _run_git(runner, repo_root, "show", f"{upstream_ref}:BPVERSION")
  if rc == 0 and out.strip():
    return _sanitize_branch_token(out.strip().splitlines()[0])
  return _sanitize_branch_token(upstream_sha[:10])


def _resolve_effective_test_targets(test_targets: Sequence[str]) -> list[str]:
  resolved = list(test_targets)
  if tuple(test_targets) == DEFAULT_TEST_TARGETS:
    if importlib.util.find_spec("opendbc") is not None:
      for t in OPTIONAL_OPENDBC_TEST_TARGETS:
        if t not in resolved:
          resolved.append(t)
    if importlib.util.find_spec("pyray") is not None:
      for t in OPTIONAL_PYRAY_TEST_TARGETS:
        if t not in resolved:
          resolved.append(t)
  return resolved


def _run_unit_tests(
  worktree: Path,
  runner: CommandRunner,
  python_exe: str,
  test_targets: Sequence[str] = DEFAULT_TEST_TARGETS,
) -> tuple[bool, dict[str, Any]]:
  effective = _resolve_effective_test_targets(test_targets)
  existing = [t for t in effective if (worktree / t).exists()]
  if not existing:
    return False, {"error": "No test targets found in worktree", "targets": list(test_targets)}
  test_runner = worktree / "tools" / "test_runner.py"
  if test_runner.is_file():
    cmd = [python_exe, str(test_runner), *existing]
  else:
    cmd = [python_exe, "-m", "unittest", "discover", "-s", existing[0], "-p", "test_*.py"]
  env = {"PYTHONPATH": str(worktree), "PYTHONWARNINGS": "error"}
  rc, out, err = runner(cmd, worktree, env)
  combined = (out + "\n" + err).strip()
  return rc == 0, {
    "returncode": rc,
    "targets": existing,
    "tail": _tail_lines(combined, 25),
  }


def _run_hooks_check(
  worktree: Path,
  runner: CommandRunner,
  python_exe: str,
  upstream_remote: str,
) -> tuple[bool, dict[str, Any]]:
  script = worktree / ".github" / "bluepilot_hooks.py"
  if not script.is_file():
    return False, {"error": ".github/bluepilot_hooks.py missing"}

  # Prefer mirrored bp-sunnypilot ref if present in repo
  candidate_refs = (f"{upstream_remote}/bp-sunnypilot", "bp-sunnypilot")
  chosen_ref: str | None = None
  for ref in candidate_refs:
    rc_ref, _, _ = _run_git(runner, worktree, "rev-parse", "--verify", "--quiet", ref)
    if rc_ref == 0:
      chosen_ref = ref
      break

  if chosen_ref is not None:
    rc, out, err = runner([python_exe, str(script), chosen_ref, "HEAD"], worktree, None)
    return rc == 0, {
      "mode": "bluepilot_hooks.py",
      "ref": chosen_ref,
      "returncode": rc,
      "output": _tail_lines((out + "\n" + err).strip(), 25),
    }

  # Fallback when bp-sunnypilot mirror ref isn't fetched locally: validate hook list syntax
  # and ensure every upstream file touched since merge-base with HEAD~1 is listed.
  hook_list_path = worktree / ".github" / "bluepilot-hooks.txt"
  if not hook_list_path.is_file():
    return False, {"error": ".github/bluepilot-hooks.txt missing"}
  listed = {
    ln.split("#", 1)[0].strip()
    for ln in hook_list_path.read_text(encoding="utf-8").splitlines()
  } - {""}
  rc_diff, diff_out, _ = _run_git(runner, worktree, "diff", "--name-only", "HEAD~1", "HEAD")
  unlisted: list[str] = []
  if rc_diff == 0:
    for rel in diff_out.splitlines():
      path = rel.strip()
      if not path:
        continue
      if path.startswith(("bluepilot/", "flywheel/", "scripts/", "openpilot/selfdrive/ui/bp/", ".github/bluepilot-hooks.txt")):
        continue
      if path not in listed:
        unlisted.append(path)
  return len(unlisted) == 0, {
    "mode": "fallback_hook_list_audit",
    "unlisted": unlisted,
    "listed_count": len(listed),
  }


def _run_replay_gates(
  worktree: Path,
  runner: CommandRunner,
  python_exe: str,
) -> tuple[bool, dict[str, Any]]:
  cmd = [python_exe, "-m", "bluepilot.selfdrive.anticipate.replay_bench", "--synthetic"]
  env = {"PYTHONPATH": str(worktree)}
  rc, out, err = runner(cmd, worktree, env)
  if rc != 0:
    return False, {"returncode": rc, "tail": _tail_lines((out + "\n" + err).strip(), 25)}
  try:
    payload = json.loads(out)
    passed = bool(payload.get("all_gates_passed", False))
    gates_summary = {
      name: bool(g.get("passed", False))
      for name, g in (payload.get("gates") or {}).items()
      if isinstance(g, Mapping)
    }
    return passed, {
      "returncode": rc,
      "all_gates_passed": passed,
      "gates": gates_summary,
      "total_frames": int(payload.get("total_frames", 0)),
    }
  except (ValueError, TypeError) as exc:
    return False, {"returncode": rc, "error": f"Failed to parse replay_bench JSON: {exc}"}


def _build_deploy_command(cfg: FlywheelConfig, test_branch: str) -> str:
  return f".\\scripts\\maverick_ssh_tools.ps1 -Action Deploy -DeviceIp {cfg.comma_ip} -Branch {test_branch}"


def _cleanup_worktree(runner: CommandRunner, repo_root: Path, worktree_path: Path) -> None:
  _run_git(runner, repo_root, "worktree", "remove", "--force", str(worktree_path))
  _run_git(runner, repo_root, "worktree", "prune")
  if worktree_path.exists():
    shutil.rmtree(worktree_path, ignore_errors=True)


def run_bluepilot_sync(
  db: FlywheelDB | None,
  cfg: FlywheelConfig | None = None,
  *,
  base_branch: str = "maverick-anticipate",
  fetch: bool = True,
  push_on_green: bool = True,
  force: bool = False,
  python_exe: str | None = None,
  command_runner: CommandRunner | None = None,
  run_tests_fn: Callable[[Path], tuple[bool, dict[str, Any]]] | None = None,
  run_hooks_fn: Callable[[Path], tuple[bool, dict[str, Any]]] | None = None,
  run_gates_fn: Callable[[Path], tuple[bool, dict[str, Any]]] | None = None,
) -> SyncRunResult:
  """Check upstream BluePilot `bp-current`, merge in an isolated worktree, and verify all checks.

  NEVER auto-deploys code to the comma four; only pushes the verified `sync/bp-<ver>` test
  branch to `cfg.fork_remote` when all tests, hooks, and 4 replay gates pass.
  """
  config = cfg or FlywheelConfig.from_env()
  ensure_directories(config, include_cold=False)
  runner = command_runner or _default_command_runner
  py = python_exe or sys.executable
  repo_root = config.repo_root
  upstream_ref = f"{config.upstream_remote}/{config.upstream_branch}"
  run_id = f"sync-{uuid.uuid4().hex[:10]}"
  created_at = utc_now_iso()

  # 1. Optionally fetch upstream bp-current (and bp-sunnypilot mirror if available)
  if fetch:
    rc_fetch, _, fetch_err = _run_git(runner, repo_root, "fetch", config.upstream_remote, config.upstream_branch)
    if rc_fetch != 0:
      result = SyncRunResult(
        run_id=run_id,
        created_at=created_at,
        upstream_ref=upstream_ref,
        upstream_sha="",
        upstream_version="unknown",
        base_branch=base_branch,
        test_branch="",
        status="fetch_failed",
        summary={"error": _tail_lines(fetch_err, 15)},
      )
      if db is not None:
        db.add_sync_run(
          run_id, upstream_ref, "", "",
          tests_passed=False, hooks_ok=False, gates_passed=False,
          summary=result.summary, status=result.status, created_at=created_at,
        )
      return result
    # Best-effort fetch of bp-sunnypilot for bluepilot_hooks.py
    _run_git(runner, repo_root, "fetch", config.upstream_remote, "bp-sunnypilot")

  # 2. Resolve upstream commit SHA and version label
  rc_sha, sha_out, sha_err = _run_git(runner, repo_root, "rev-parse", upstream_ref)
  if rc_sha != 0 or not sha_out.strip():
    result = SyncRunResult(
      run_id=run_id,
      created_at=created_at,
      upstream_ref=upstream_ref,
      upstream_sha="",
      upstream_version="unknown",
      base_branch=base_branch,
      test_branch="",
      status="ref_not_found",
      summary={"error": _tail_lines(sha_err, 15) or f"Could not resolve {upstream_ref}"},
    )
    if db is not None:
      db.add_sync_run(
        run_id, upstream_ref, "", "",
        tests_passed=False, hooks_ok=False, gates_passed=False,
        summary=result.summary, status=result.status, created_at=created_at,
      )
    return result

  upstream_sha = sha_out.strip()
  upstream_version = _detect_upstream_version(runner, repo_root, upstream_ref, upstream_sha)
  test_branch = f"sync/bp-{upstream_version}"

  # 3. Skip churn when upstream_sha is already merged into base_branch (unless forced)
  rc_anc, _, _ = _run_git(runner, repo_root, "merge-base", "--is-ancestor", upstream_sha, base_branch)
  if rc_anc == 0 and not force:
    summary = {
      "already_up_to_date": True,
      "upstream_version": upstream_version,
      "base_branch": base_branch,
      "auto_deploy_disabled": True,
    }
    result = SyncRunResult(
      run_id=run_id,
      created_at=created_at,
      upstream_ref=upstream_ref,
      upstream_sha=upstream_sha,
      upstream_version=upstream_version,
      base_branch=base_branch,
      test_branch=base_branch,
      tests_passed=True,
      hooks_ok=True,
      gates_passed=True,
      pushed=False,
      status="up_to_date",
      deploy_command=_build_deploy_command(config, base_branch),
      summary=summary,
    )
    if db is not None:
      db.add_sync_run(
        run_id, upstream_ref, upstream_sha, base_branch,
        tests_passed=True, hooks_ok=True, gates_passed=True,
        summary=result.summary, status=result.status, created_at=created_at,
      )
    return result

  # 4. Create isolated git worktree (never touches Jared's active checkout)
  worktree_path = config.worktrees_dir / run_id
  if worktree_path.exists():
    _cleanup_worktree(runner, repo_root, worktree_path)

  rc_wt, _, wt_err = _run_git(
    runner,
    repo_root,
    "worktree",
    "add",
    "--force",
    "-B",
    test_branch,
    str(worktree_path),
    base_branch,
  )
  if rc_wt != 0:
    result = SyncRunResult(
      run_id=run_id,
      created_at=created_at,
      upstream_ref=upstream_ref,
      upstream_sha=upstream_sha,
      upstream_version=upstream_version,
      base_branch=base_branch,
      test_branch=test_branch,
      status="worktree_failed",
      summary={"error": _tail_lines(wt_err, 15)},
    )
    if db is not None:
      db.add_sync_run(
        run_id, upstream_ref, upstream_sha, test_branch,
        tests_passed=False, hooks_ok=False, gates_passed=False,
        summary=result.summary, status=result.status, created_at=created_at,
      )
    return result

  tests_ok = False
  hooks_ok = False
  gates_ok = False
  pushed = False
  conflicts: list[str] = []
  summary: dict[str, Any] = {
    "upstream_version": upstream_version,
    "base_branch": base_branch,
    "auto_deploy_disabled": True,
  }
  status = "failed"
  deploy_cmd = ""

  try:
    # 5. Merge upstream ref inside the isolated worktree
    rc_merge, merge_out, merge_err = _run_git(
      runner,
      worktree_path,
      "-c", "user.name=Maverick Flywheel",
      "-c", "user.email=flywheel@localhost",
      "-c", "commit.gpgsign=false",
      "merge", "--no-edit", "--no-ff", upstream_ref,
    )
    if rc_merge != 0:
      _, conf_out, _ = _run_git(runner, worktree_path, "diff", "--name-only", "--diff-filter=U")
      conflicts = sorted(ln.strip() for ln in conf_out.splitlines() if ln.strip())
      _run_git(runner, worktree_path, "merge", "--abort")
      status = "conflict"
      summary["conflicts"] = conflicts
      summary["merge_output"] = _tail_lines((merge_out + "\n" + merge_err).strip(), 25)
    else:
      # 6. Run unit tests, hooks check, and 4-Gate replay bench
      if run_tests_fn is not None:
        tests_ok, test_detail = run_tests_fn(worktree_path)
      else:
        tests_ok, test_detail = _run_unit_tests(worktree_path, runner, py)
      summary["tests"] = test_detail

      if run_hooks_fn is not None:
        hooks_ok, hooks_detail = run_hooks_fn(worktree_path)
      else:
        hooks_ok, hooks_detail = _run_hooks_check(worktree_path, runner, py, config.upstream_remote)
      summary["hooks"] = hooks_detail

      if run_gates_fn is not None:
        gates_ok, gates_detail = run_gates_fn(worktree_path)
      else:
        gates_ok, gates_detail = _run_replay_gates(worktree_path, runner, py)
      summary["gates"] = gates_detail

      if tests_ok and hooks_ok and gates_ok:
        deploy_cmd = _build_deploy_command(config, test_branch)
        summary["deploy_command"] = deploy_cmd
        if push_on_green:
          rc_push, _, push_err = _run_git(runner, worktree_path, "push", "-u", config.fork_remote, test_branch)
          pushed = rc_push == 0
          summary["push_remote"] = config.fork_remote
          summary["pushed"] = pushed
          if not pushed:
            summary["push_error"] = _tail_lines(push_err, 15)
            status = "push_failed"
          else:
            status = "ready_for_review"
        else:
          status = "ready_for_review"
      else:
        status = "checks_failed"
  finally:
    _cleanup_worktree(runner, repo_root, worktree_path)

  result = SyncRunResult(
    run_id=run_id,
    created_at=created_at,
    upstream_ref=upstream_ref,
    upstream_sha=upstream_sha,
    upstream_version=upstream_version,
    base_branch=base_branch,
    test_branch=test_branch,
    tests_passed=tests_ok,
    hooks_ok=hooks_ok,
    gates_passed=gates_ok,
    pushed=pushed,
    status=status,
    conflicts=conflicts,
    deploy_command=deploy_cmd,
    summary=summary,
  )

  if db is not None:
    db.add_sync_run(
      run_id,
      upstream_ref,
      upstream_sha,
      test_branch,
      tests_passed=tests_ok,
      hooks_ok=hooks_ok,
      gates_passed=gates_ok,
      summary=result.summary,
      status=result.status,
      created_at=created_at,
    )
  return result


# Friendly alias for Control Center button wiring
check_upstream_sync = run_bluepilot_sync


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Maverick Flywheel weekly BluePilot bp-current sync & verification")
  parser.add_argument("--base-branch", default="maverick-anticipate", help="Local branch to merge upstream into")
  parser.add_argument("--no-fetch", action="store_true", help="Skip git fetch before merging")
  parser.add_argument("--no-push", action="store_true", help="Do not push sync/bp-<ver> branch to fork remote")
  parser.add_argument("--force", action="store_true", help="Run worktree verification even if already up-to-date")
  parser.add_argument("--hot-root", default=None, help="Override Flywheel hot SSD root")
  parser.add_argument("--comma-ip", default=None, help="Override comma four LAN IP")
  args = parser.parse_args(list(argv) if argv is not None else None)

  overrides: dict[str, Any] = {}
  if args.hot_root:
    overrides["hot_root"] = Path(args.hot_root)
  if args.comma_ip:
    overrides["comma_ip"] = args.comma_ip
  cfg = FlywheelConfig.from_env(**overrides)
  ensure_directories(cfg, include_cold=False)
  with FlywheelDB(cfg.db_path) as db:
    res = run_bluepilot_sync(
      db,
      cfg,
      base_branch=args.base_branch,
      fetch=not args.no_fetch,
      push_on_green=not args.no_push,
      force=args.force,
    )
  print(json.dumps(res.to_dict(), indent=2))
  return 0 if res.status in ("up_to_date", "ready_for_review") else 1


if __name__ == "__main__":
  raise SystemExit(main())
