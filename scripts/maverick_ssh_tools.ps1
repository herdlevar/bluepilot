<#
.SYNOPSIS
  Maverick Anticipatory Pilot — Phase 0 Comma Four SSH Toolkit (Windows PowerShell).

.DESCRIPTION
  Interactive or parameterized helper for auditing a comma four running BluePilot,
  pulling recent Maverick driving routes for PC offline replay, and safely deploying
  the `maverick-anticipate` branch (with Shadow Mode enforced ON by default).

.PARAMETER Action
  Audit      - Inspect git branch/commit, BPVERSION, Ford fingerprint, mapd,
               WifiFavoriteSSID, 12V battery voltage, disk space, and recent routes.
  PullRoutes - SCP the latest N routes (fcamera.hevc, rlog.zst / qlog.zst) into routes/.
  Deploy     - Sync the `maverick-anticipate` branch to /data/openpilot on the comma four
               and enforce AnticipateShadowMode=1 unless -AllowActiveBraking is explicitly set.

.PARAMETER DeviceIp
  LAN IP address or hostname of the comma four (e.g. 192.168.1.42). Prompted if omitted.

.PARAMETER User
  SSH username on the comma four (default: comma).

.PARAMETER SshKey
  Optional path to SSH private key (uses default OpenSSH agent/config if omitted).

.PARAMETER RouteCount
  Number of most-recent route segments to pull with -Action PullRoutes (default: 5).

.PARAMETER LocalRoutesDir
  Local destination directory for pulled routes (default: <repo>\routes).

.PARAMETER Branch
  Git branch name to deploy with -Action Deploy (default: maverick-anticipate).

.PARAMETER RemoteRepoPath
  Remote openpilot checkout path on comma four (default: /data/openpilot).

.PARAMETER AllowActiveBraking
  Safety override for -Action Deploy. By default Deploy forces AnticipateShadowMode=1
  so active anticipatory braking stays disabled until Phase 1/2 shadow telemetry passes.

.EXAMPLE
  .\scripts\maverick_ssh_tools.ps1 -Action Audit -DeviceIp 192.168.1.42

.EXAMPLE
  .\scripts\maverick_ssh_tools.ps1 -Action PullRoutes -DeviceIp 192.168.1.42 -RouteCount 8

.EXAMPLE
  .\scripts\maverick_ssh_tools.ps1 -Action Deploy -DeviceIp 192.168.1.42
#>
[CmdletBinding()]
param(
  [ValidateSet("Audit", "PullRoutes", "Deploy")]
  [string]$Action,

  [string]$DeviceIp,

  [string]$User = "comma",

  [string]$SshKey = "",

  [ValidateRange(1, 100)]
  [int]$RouteCount = 5,

  [string]$LocalRoutesDir = "",

  [string]$Branch = "maverick-anticipate",

  [string]$RemoteRepoPath = "/data/openpilot",

  [switch]$AllowActiveBraking
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($LocalRoutesDir)) {
  $LocalRoutesDir = Join-Path $RepoRoot "routes"
}

function Require-Command {
  param([string]$Name)
  if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
    throw "Required command '$Name' was not found in PATH. Install Windows OpenSSH Client or Git for Windows."
  }
}

function Get-SshBaseArgs {
  $batchMode = if (-not [string]::IsNullOrWhiteSpace($SshKey)) { "yes" } else { "no" }
  $argsList = @(
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=15",
    "-o", "StrictHostKeyChecking=accept-new",
    "-o", "BatchMode=$batchMode"
  )
  if (-not [string]::IsNullOrWhiteSpace($SshKey)) {
    $argsList += @("-i", $SshKey)
  }
  return $argsList
}

function Invoke-RemoteBash {
  param(
    [string]$Target,
    [string]$Script
  )
  $sshArgs = Get-SshBaseArgs
  $normalized = ($Script -replace "`r`n", "`n") -replace "`r", "`n"
  $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($normalized))
  $result = & ssh @sshArgs $Target "echo $b64 | base64 -d | bash"
  if ($LASTEXITCODE -ne 0) {
    throw "SSH command failed with exit code $LASTEXITCODE against $Target"
  }
  return $result
}

function Ensure-InteractiveInputs {
  if ([string]::IsNullOrWhiteSpace($script:DeviceIp)) {
    $script:DeviceIp = (Read-Host "Enter comma four LAN IP (e.g. 192.168.1.42)").Trim()
    if ([string]::IsNullOrWhiteSpace($script:DeviceIp)) {
      throw "DeviceIp is required."
    }
  }
  if ([string]::IsNullOrWhiteSpace($script:Action)) {
    Write-Host "Select action:" -ForegroundColor Cyan
    Write-Host "  1) Audit       - Inspect branch, BPVERSION, Maverick fingerprint, mapd, Wi-Fi, 12V, routes"
    Write-Host "  2) PullRoutes  - Pull latest N routes (fcamera.hevc, rlog.zst/qlog.zst) into routes/"
    Write-Host "  3) Deploy      - Sync $Branch safely to comma four (Shadow Mode ON by default)"
    $choice = (Read-Host "Choice [1-3]").Trim()
    switch ($choice) {
      "1" { $script:Action = "Audit" }
      "2" { $script:Action = "PullRoutes" }
      "3" { $script:Action = "Deploy" }
      default { throw "Invalid choice '$choice'. Expected 1, 2, or 3." }
    }
  }
}

function Invoke-Audit {
  param([string]$Target)

  Write-Host "=== Auditing comma four ($Target) ===" -ForegroundColor Cyan
  $auditScript = @'
set -u
REPO="__REPO_PATH__"
PARAMS_DIR="/data/params/d"
REALDATA="/data/media/0/realdata"
PY="/usr/local/venv/bin/python"
[ -x "$PY" ] || PY="python3"
export PYTHONPATH="$REPO:$REPO/msgq_repo:$REPO/opendbc_repo:${PYTHONPATH:-}"

echo "--- Git & BluePilot Version ---"
if [ -d "$REPO/.git" ]; then
  git -C "$REPO" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "branch: unknown"
  git -C "$REPO" log -1 --oneline 2>/dev/null || echo "commit: unknown"
  git -C "$REPO" status --short 2>/dev/null | head -n 20
else
  echo "Repo not found at $REPO"
fi
if [ -f "$REPO/BPVERSION" ]; then
  echo "BPVERSION: $(cat "$REPO/BPVERSION")"
else
  echo "BPVERSION: <missing>"
fi

echo ""
echo "--- Ford Maverick Fingerprint & Params ---"
for key in WifiFavoriteSSID MaverickSmartPower MaverickPowerMinVoltage MaverickPowerHomeWindowMin MaverickPowerAwayWindowSec MaverickDevStayAwake AnticipateEnabled AnticipateShadowMode AnticipateHudEnabled AnticipateRegenProfile AnticipateOsmIndexPath vbatt_pause_charging; do
  if [ -f "$PARAMS_DIR/$key" ]; then
    val=$(tr -d '\0' < "$PARAMS_DIR/$key" | head -c 160)
    echo "  $key = $val"
  else
    echo "  $key = <unset>"
  fi
done

if [ -f "$PARAMS_DIR/CarParamsPersistent" ] || [ -f "$PARAMS_DIR/CarParamsCache" ]; then
  "$PY" - <<'PY' 2>/dev/null || echo "  (could not decode CarParams bytes)"
import sys
sys.path.insert(0, "__REPO_PATH__")
try:
  try:
    from openpilot.common.params import Params
    from openpilot.cereal import messaging
    from opendbc.car.structs import car
  except ImportError:
    try:
      from openpilot.common.params import Params
    except ImportError:
      from common.params import Params
    import cereal.messaging as messaging
    from opendbc.car.structs import car
  p = Params()
  for k in ("CarParamsPersistent", "CarParamsCache"):
    raw = p.get(k)
    if raw:
      cp = messaging.log_from_bytes(raw, car.CarParams)
      print(f"  {k}: brand={cp.brand} fingerprint={cp.carFingerprint} openpilotLong={cp.openpilotLongitudinalControl}")
      break
except Exception as exc:
  print(f"  CarParams decode unavailable: {exc}")
PY
else
  echo "  CarParamsPersistent/Cache: <unset>"
fi

echo ""
echo "--- mapd Status & OSM Index ---"
pgrep -af mapd || echo "  mapd process: not running"
ls -lh /data/media/0/osm 2>/dev/null || echo "  /data/media/0/osm: <not present>"

echo ""
echo "--- 12V Battery Voltage & Power ---"
"$PY" - <<'PY' 2>/dev/null || true
import sys
sys.path.insert(0, "__REPO_PATH__")
try:
  try:
    from openpilot.common.hardware import HARDWARE
  except ImportError:
    try:
      from openpilot.system.hardware import HARDWARE
    except ImportError:
      from system.hardware import HARDWARE
  v = HARDWARE.get_voltage()
  i = HARDWARE.get_current()
  p = HARDWARE.get_current_power_draw()
  print(f"  HARDWARE voltage={v/1e6 if v > 1e5 else v/1e3:.3f}V raw={v} current={i} power_W={p:.2f}")
except Exception as exc:
  print(f"  HARDWARE probe unavailable: {exc}")
PY
for path in /sys/class/power_supply/bms/voltage_now /sys/class/power_supply/battery/voltage_now /sys/class/power_supply/usb/voltage_now; do
  if [ -r "$path" ]; then
    echo "  $path = $(cat "$path")"
  fi
done
"$PY" - <<'PY' 2>/dev/null || true
import sys
sys.path.insert(0, "__REPO_PATH__")
try:
  try:
    import openpilot.cereal.messaging as messaging
  except ImportError:
    import cereal.messaging as messaging
  ps = messaging.recv_one(messaging.sub_sock("pandaStates", conflate=True, timeout=300))
  if ps and len(ps.pandaStates) > 0:
    st = ps.pandaStates[0]
    print(f"  pandaState[0]: powerSaveEnabled={st.powerSaveEnabled} safetyModel={st.safetyModel} ignitionLine={st.ignitionLine} ignitionCan={st.ignitionCan}")
  periph = messaging.recv_one(messaging.sub_sock("peripheralState", conflate=True, timeout=700))
  if periph:
    print(f"  peripheralState: 12V={periph.peripheralState.voltage/1e3:.3f}V current={periph.peripheralState.current}mA")
except Exception as exc:
  print(f"  pandaState probe unavailable: {exc}")
PY

echo ""
echo "--- Disk Space ---"
df -h /data /data/media/0 2>/dev/null | awk 'NR==1 || !seen[$0]++'

echo ""
echo "--- Recent Routes (latest 15 segments) ---"
if [ -d "$REALDATA" ]; then
  ls -1dt "$REALDATA"/*--* 2>/dev/null | head -n 15 | while read -r seg; do
    name=$(basename "$seg")
    has_fcam=$([ -f "$seg/fcamera.hevc" ] && echo "fcam" || echo "-")
    has_rlog=$([ -f "$seg/rlog.zst" ] && echo "rlog.zst" || ([ -f "$seg/rlog" ] && echo "rlog" || echo "-"))
    has_qlog=$([ -f "$seg/qlog.zst" ] && echo "qlog.zst" || ([ -f "$seg/qlog" ] && echo "qlog" || echo "-"))
    printf "  %-42s [%s | %s | %s]\n" "$name" "$has_fcam" "$has_rlog" "$has_qlog"
  done
else
  echo "  $REALDATA not found"
fi
'@
  $auditScript = $auditScript.Replace("__REPO_PATH__", $RemoteRepoPath)
  Invoke-RemoteBash -Target $Target -Script $auditScript
}

function Invoke-PullRoutes {
  param([string]$Target)

  Write-Host "=== Pulling latest $RouteCount route segments from $Target ===" -ForegroundColor Cyan
  New-Item -ItemType Directory -Force -Path $LocalRoutesDir | Out-Null

  $listScript = @"
REALDATA="/data/media/0/realdata"
if [ -d "`$REALDATA" ]; then
  ls -1dt "`$REALDATA"/*--* 2>/dev/null | head -n $RouteCount | xargs -r -n1 basename
fi
"@
  $segments = @(Invoke-RemoteBash -Target $Target -Script $listScript | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
  if ($segments.Count -eq 0) {
    Write-Warning "No route segments found under /data/media/0/realdata on $Target."
    return
  }

  $scpBase = Get-SshBaseArgs
  foreach ($seg in $segments) {
    $segName = $seg.Trim()
    $destDir = Join-Path $LocalRoutesDir $segName
    New-Item -ItemType Directory -Force -Path $destDir | Out-Null
    Write-Host "  Segment: $segName" -ForegroundColor Green

    foreach ($fname in @("fcamera.hevc", "rlog.zst", "qlog.zst", "rlog", "qlog")) {
      $remoteFile = "/data/media/0/realdata/$segName/$fname"
      $checkCmd = "test -f '$remoteFile' && echo YES || echo NO"
      $sshArgs = Get-SshBaseArgs
      $exists = (& ssh @sshArgs $Target $checkCmd).Trim()
      if ($exists -eq "YES") {
        $localFile = Join-Path $destDir $fname
        if (Test-Path $localFile) {
          Write-Host "    [skip] $fname already exists locally"
          continue
        }
        Write-Host "    [scp]  $fname -> $localFile"
        & scp @scpBase "${Target}:${remoteFile}" "$localFile"
        if ($LASTEXITCODE -ne 0) {
          Write-Warning "Failed to copy $remoteFile (exit $LASTEXITCODE)"
        }
      }
    }
  }

  Write-Host "Done. Routes saved under: $LocalRoutesDir" -ForegroundColor Cyan
}

function Invoke-Deploy {
  param([string]$Target)

  Require-Command "git"
  Write-Host "=== Deploying branch '$Branch' safely to $Target ($RemoteRepoPath) ===" -ForegroundColor Cyan

  $currentBranch = (& git -C $RepoRoot rev-parse --abbrev-ref HEAD).Trim()
  if ($currentBranch -ne $Branch) {
    Write-Warning "Local repo is on branch '$currentBranch' (deploy target is '$Branch')."
  }
  $dirty = & git -C $RepoRoot status --porcelain
  if ($dirty) {
    Write-Warning "Local working tree has uncommitted changes; only committed history on '$Branch' is pushed via git."
  }

  $sshRemoteName = "comma-four"
  $remoteUrl = "ssh://${Target}${RemoteRepoPath}"
  $existingUrl = & git -C $RepoRoot remote get-url $sshRemoteName 2>$null
  if ($LASTEXITCODE -ne 0) {
    & git -C $RepoRoot remote add $sshRemoteName $remoteUrl
  } elseif ($existingUrl.Trim() -ne $remoteUrl) {
    & git -C $RepoRoot remote set-url $sshRemoteName $remoteUrl
  }

  $stagingRef = "refs/heads/${Branch}-incoming"
  Write-Host "  Pushing local '$Branch' -> ${Target}:${stagingRef} ..." -ForegroundColor Green
  $envBackup = $env:GIT_SSH_COMMAND
  try {
    if (-not [string]::IsNullOrWhiteSpace($SshKey)) {
      $escapedKey = $SshKey -replace "\\", "/"
      $env:GIT_SSH_COMMAND = "ssh -i `"$escapedKey`" -o ConnectTimeout=10"
    }
    & git -C $RepoRoot push $sshRemoteName "${Branch}:${stagingRef}"
    if ($LASTEXITCODE -ne 0) {
      throw "git push to $Target failed (exit $LASTEXITCODE)."
    }
  } finally {
    $env:GIT_SSH_COMMAND = $envBackup
  }

  $shadowFlag = if ($AllowActiveBraking) { "0" } else { "1" }
  if (-not $AllowActiveBraking) {
    Write-Host "  Safety gate: enforcing AnticipateShadowMode=1 (Shadow Mode ON, no active braking)." -ForegroundColor Yellow
  } else {
    Write-Warning "AllowActiveBraking was specified! AnticipateShadowMode will be set to 0."
  }

  $deployScript = @'
set -euo pipefail
REPO="__REPO_PATH__"
BRANCH="__BRANCH__"
STAGING="${BRANCH}-incoming"
SHADOW_FLAG="__SHADOW_FLAG__"
PARAMS_DIR="/data/params/d"

cd "$REPO"
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "ERROR: $REPO has uncommitted local modifications on the comma four. Aborting checkout."
  git status --short
  exit 1
fi

git checkout -B "$BRANCH" "$STAGING"
git branch -D "$STAGING" || true

mkdir -p "$PARAMS_DIR"
if [ "$SHADOW_FLAG" = "1" ]; then
  printf "1" > "$PARAMS_DIR/AnticipateShadowMode"
  echo "Enforced AnticipateShadowMode=1 (log & HUD only)."
fi

echo "Now on: $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
echo "Shadow mode param: $(cat "$PARAMS_DIR/AnticipateShadowMode" 2>/dev/null || echo '<unset>')"
echo "AnticipateEnabled param: $(cat "$PARAMS_DIR/AnticipateEnabled" 2>/dev/null || echo '<unset>')"
echo "NOTE: Run 'scons -j4' (or reboot) on the comma four after params_keys.h / capnp schema updates."
'@
  $deployScript = $deployScript.Replace("__REPO_PATH__", $RemoteRepoPath)
  $deployScript = $deployScript.Replace("__BRANCH__", $Branch)
  $deployScript = $deployScript.Replace("__SHADOW_FLAG__", $shadowFlag)

  Invoke-RemoteBash -Target $Target -Script $deployScript
  Write-Host "Deploy complete." -ForegroundColor Cyan
}

Require-Command "ssh"
Require-Command "scp"
Ensure-InteractiveInputs

$TargetHost = "${User}@${DeviceIp}"

switch ($Action) {
  "Audit"      { Invoke-Audit -Target $TargetHost }
  "PullRoutes" { Invoke-PullRoutes -Target $TargetHost }
  "Deploy"     { Invoke-Deploy -Target $TargetHost }
}
