<#
.SYNOPSIS
  Deploy Maverick Continuous Self-Improving Flywheel v2 to always-on server nr200 (freez@192.168.86.58).

.DESCRIPTION
  Deploys the reboot-proof split-storage Maverick Flywheel v2 stack to nr200
  (Windows + Git Bash SSH + Docker Compose v2 + NVIDIA RTX 4060 GPU passthrough):
    - Hot active volume:  F:\MaverickPilot (/f/MaverickPilot, SMB Y:\MaverickPilot) -> /data/maverick
      (Internal Storage Spaces — immune to USB E: Docker Desktop boot races!)
    - Cold route archive: E:\MaverickPilot\routes (/e/MaverickPilot/routes, SMB Z:\MaverickPilot\routes) -> /data/cold_routes
    - 4 always-on containers:
        1. maverick-control-center  (:8095 Web UI + REST API; leaves 8088 free for QuantPod)
        2. maverick-route-watcher   (CPU LAN pull + pycapnp rlog.zst hard-case miner)
        3. maverick-sync-scheduler  (Weekly BluePilot sync + monthly WA OSM refresh)
        4. maverick-teacher-gpu     (nr200 RTX 4060 continuous YOLO11x auto-labeler)
    - 30-second Windows startup watchdog task (`MaverickFlywheel-BootWatchdog`) on nr200 so
      any delayed USB E: mount attaches cleanly to Docker Compose after a host reboot.

  Architectural invariant: nr200 is the SOLE owner of F:\MaverickPilot\flywheel.sqlite
  (/data/maverick/flywheel.sqlite). The RTX 5080 gaming PC NEVER opens SQLite over SMB —
  it communicates strictly over HTTP via http://192.168.86.58:8095 (also
  http://nr200.local:8095 and NordVPN Meshnet http://100.73.208.174:8095).

.PARAMETER HostName
  LAN IP or hostname of nr200 (default: 192.168.86.58).

.PARAMETER User
  SSH username on nr200 (default: freez).

.PARAMETER Mode
  Auto   - Prefer Docker Compose when `docker info` succeeds on nr200; otherwise Native Python.
  Docker - Deploy 4-container stack via `docker compose -f docker/docker-compose.flywheel.yml up -d --build`.
  Native - Deploy via native Python on nr200.

.PARAMETER RemoteShareDir
  Local SMB mount path pointing at nr200's hot app folder on F: (default: Y:\MaverickPilot\app).
  Falls back to SCP/tar over SSH if the SMB share is not mounted.

.PARAMETER ServerBashDir
  Git Bash path to the hot app folder on nr200 (default: /f/MaverickPilot/app).

.PARAMETER DataDir
  Git Bash path to the hot MaverickPilot volume on internal F: (default: /f/MaverickPilot).

.PARAMETER ColdDir
  Git Bash path to the cold archived routes volume on USB E: (default: /e/MaverickPilot/routes).

.PARAMETER CommaIp
  LAN IP of the comma four (default: 192.168.86.128).

.PARAMETER Port
  Control Center HTTP port on nr200 (default: 8095; port 8088 is reserved for QuantPod).

.PARAMETER Branch
  Git branch being deployed (default: maverick-anticipate).

.PARAMETER SshKey
  Optional path to SSH private key (uses default passwordless SSH agent/config if omitted).

.PARAMETER SkipArtifacts
  Skip copying local baseline ONNX models and wa_maverick_stops.sqlite.

.PARAMETER SkipWatchdog
  Skip registering the 30-second Windows startup watchdog task on nr200.

.PARAMETER DryRun
  Print deployment steps without modifying nr200.

.EXAMPLE
  .\scripts\deploy_nr200.ps1

.EXAMPLE
  .\scripts\deploy_nr200.ps1 -Mode Docker -HostName 192.168.86.58 -User freez -DryRun
#>
[CmdletBinding()]
param(
  [string]$HostName = "192.168.86.58",

  [string]$User = "freez",

  [ValidateSet("Auto", "Docker", "Native")]
  [string]$Mode = "Auto",

  [string]$RemoteShareDir = "Y:\MaverickPilot\app",

  [string]$ServerBashDir = "/f/MaverickPilot/app",

  [string]$DataDir = "/f/MaverickPilot",

  [string]$ColdDir = "/e/MaverickPilot/routes",

  [string]$CommaIp = "192.168.86.128",

  [ValidateRange(1024, 65535)]
  [int]$Port = 8095,

  [string]$Branch = "maverick-anticipate",

  [string]$SshKey = "",

  [switch]$SkipArtifacts,

  [switch]$SkipWatchdog,

  [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Target = "${User}@${HostName}"
$ShareDataRoot = Split-Path -Parent $RemoteShareDir
$WatchdogTaskName = "MaverickFlywheel-BootWatchdog"

function Require-Command {
  param([string]$Name)
  if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
    throw "Required command '$Name' not found in PATH."
  }
}

function Get-SshArgs {
  $list = @(
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=15",
    "-o", "StrictHostKeyChecking=accept-new",
    "-o", "BatchMode=yes"
  )
  if (-not [string]::IsNullOrWhiteSpace($SshKey)) {
    $list += @("-i", $SshKey)
  }
  return $list
}

function Invoke-RemoteBash {
  param([string]$Script)
  $sshArgs = Get-SshArgs
  $normalized = ($Script -replace "`r`n", "`n") -replace "`r", "`n"
  $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($normalized))
  $out = & ssh @sshArgs $Target "echo $b64 | base64 -d | bash"
  if ($LASTEXITCODE -ne 0) {
    throw "Remote Git Bash command failed on $Target (exit $LASTEXITCODE)"
  }
  return $out
}

function Probe-ServerCapabilities {
  Write-Host "=== Probing nr200 ($Target) capabilities ===" -ForegroundColor Cyan
  $probeScript = @'
set -u
HAS_DOCKER=0
HAS_COMPOSE=0
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  HAS_DOCKER=1
  if docker compose version >/dev/null 2>&1; then
    HAS_COMPOSE=1
  fi
fi
PY_PATH=$(command -v python 2>/dev/null || command -v python3 2>/dev/null || echo "")
DATA_ROOT="__DATA_DIR__"
COLD_ROOT="__COLD_DIR__"
DATA_WIN=$(cygpath -m "$DATA_ROOT" 2>/dev/null || echo "$DATA_ROOT")
COLD_WIN=$(cygpath -m "$COLD_ROOT" 2>/dev/null || echo "$COLD_ROOT")
mkdir -p "$DATA_ROOT" 2>/dev/null || true
mkdir -p "$COLD_ROOT" 2>/dev/null || true
DATA_READY=0
[ -d "$DATA_ROOT" ] && DATA_READY=1
COLD_READY=0
[ -d "$COLD_ROOT" ] && COLD_READY=1
printf '{"docker":%s,"compose":%s,"python":"%s","data_win":"%s","cold_win":"%s","data_ready":%s,"cold_ready":%s}\n' \
  "$HAS_DOCKER" "$HAS_COMPOSE" "$PY_PATH" "$DATA_WIN" "$COLD_WIN" "$DATA_READY" "$COLD_READY"
'@
  $probeScript = $probeScript.Replace("__DATA_DIR__", $DataDir).Replace("__COLD_DIR__", $ColdDir)
  $raw = (Invoke-RemoteBash -Script $probeScript | Select-Object -Last 1).Trim()
  return ($raw | ConvertFrom-Json)
}

function Sync-RepoToServer {
  Write-Host "=== Syncing repo ($Branch) to $HostName ($ServerBashDir) ===" -ForegroundColor Cyan

  $shareDrive = [System.IO.Path]::GetPathRoot($RemoteShareDir)
  $useSmb = (-not [string]::IsNullOrWhiteSpace($shareDrive)) -and (Test-Path $shareDrive)

  if ($DryRun) {
    if ($useSmb) {
      Write-Host "  [DryRun] Fast SMB sync $RepoRoot -> $RemoteShareDir (hot $DataDir + cold $ColdDir)"
    } else {
      Write-Host "  [DryRun] SCP git archive -> ${Target}:${ServerBashDir}"
    }
    return
  }

  $prepBash = @"
set -euo pipefail
mkdir -p '$ServerBashDir' '$DataDir' '$DataDir/inbox' '$DataDir/mined' '$DataDir/dataset' '$DataDir/dataset/golden' '$DataDir/models' '$DataDir/osm' '$DataDir/routes_pending_archive' '$DataDir/logs' '$DataDir/worktrees'
mkdir -p '$ColdDir' 2>/dev/null || true
"@
  Invoke-RemoteBash -Script $prepBash | Out-Null

  if ($useSmb) {
    Write-Host "  Using fast SMB share (internal F:): $RemoteShareDir" -ForegroundColor Green
    New-Item -ItemType Directory -Force -Path $RemoteShareDir | Out-Null

    foreach ($subDir in @("flywheel", "bluepilot", "openpilot", "docker", "scripts", "tools", ".github")) {
      $srcSub = Join-Path $RepoRoot $subDir
      if (-not (Test-Path $srcSub)) { continue }
      $dstSub = Join-Path $RemoteShareDir $subDir
      & robocopy $srcSub $dstSub /MIR /XD __pycache__ .pytest_cache node_modules /XF *.pyc *.pyo /NFL /NDL /NJH /NJS /NP | Out-Null
      if ($LASTEXITCODE -ge 8) {
        throw "robocopy failed for $subDir (exit $LASTEXITCODE)"
      }
    }
    foreach ($topFile in @("BPVERSION", "pyproject.toml", "AGENTS.md", ".dockerignore")) {
      $srcFile = Join-Path $RepoRoot $topFile
      if (Test-Path $srcFile) {
        Copy-Item -Force $srcFile (Join-Path $RemoteShareDir $topFile)
      }
    }
    Write-Host "  [OK] Synced app files via SMB to $RemoteShareDir" -ForegroundColor Green
    return
  }

  # Fallback when Y:\ SMB share is not mounted: archive tracked tree and upload via scp
  Require-Command "git"
  $bundlePath = Join-Path $env:TEMP ("maverick_flywheel_" + [Guid]::NewGuid().ToString("N") + ".tar.gz")
  try {
    & git -C $RepoRoot archive --format=tar.gz -o $bundlePath HEAD
    if ($LASTEXITCODE -ne 0) {
      throw "git archive failed (exit $LASTEXITCODE). Commit changes on '$Branch' before SCP deploy."
    }
    $remoteTar = "$DataDir/deploy_bundle.tar.gz"
    $sshArgs = Get-SshArgs
    & scp @sshArgs $bundlePath "${Target}:${remoteTar}"
    if ($LASTEXITCODE -ne 0) {
      throw "scp bundle upload failed (exit $LASTEXITCODE)"
    }
    $extractBash = @"
set -euo pipefail
tar -xzf '$remoteTar' -C '$ServerBashDir'
rm -f '$remoteTar'
"@
    Invoke-RemoteBash -Script $extractBash
    Write-Host "  [OK] Synced repo archive via SCP to $ServerBashDir" -ForegroundColor Green
  } finally {
    if (Test-Path $bundlePath) {
      Remove-Item -Force $bundlePath -ErrorAction SilentlyContinue
    }
  }
}

function Sync-BaselineArtifacts {
  if ($SkipArtifacts) {
    Write-Host "Skipping baseline ONNX/OSM artifact sync (-SkipArtifacts)." -ForegroundColor Yellow
    return
  }
  Write-Host "=== Syncing baseline ONNX models & WA OSM index to $DataDir ===" -ForegroundColor Cyan

  $shareDrive = [System.IO.Path]::GetPathRoot($RemoteShareDir)
  $useSmb = (-not [string]::IsNullOrWhiteSpace($shareDrive)) -and (Test-Path $shareDrive)
  $sshArgs = Get-SshArgs

  $artifacts = @(
    @{
      Label = "Stage-1 YOLO11n 192x384 ONNX"
      LocalCandidates = @(
        (Join-Path $RepoRoot "models\yolo11n_192x384_fp32.onnx"),
        "Y:\MaverickPilot\models\yolo11n_192x384_fp32.onnx"
      )
      RelSub = "models\yolo11n_192x384_fp32.onnx"
      BashDest = "$DataDir/models/yolo11n_192x384_fp32.onnx"
    },
    @{
      Label = "Stage-2 Traffic Light + Arrow ONNX"
      LocalCandidates = @(
        (Join-Path $RepoRoot "models\stage2_tl_32x64_fp32.onnx"),
        "Y:\MaverickPilot\models\stage2_tl_32x64_fp32.onnx"
      )
      RelSub = "models\stage2_tl_32x64_fp32.onnx"
      BashDest = "$DataDir/models/stage2_tl_32x64_fp32.onnx"
    },
    @{
      Label = "Stage-2 US Speed Limit ONNX"
      LocalCandidates = @(
        (Join-Path $RepoRoot "models\stage2_sl_48x48_fp32.onnx"),
        "Y:\MaverickPilot\models\stage2_sl_48x48_fp32.onnx"
      )
      RelSub = "models\stage2_sl_48x48_fp32.onnx"
      BashDest = "$DataDir/models/stage2_sl_48x48_fp32.onnx"
    },
    @{
      Label = "Washington OSM SQLite Index"
      LocalCandidates = @(
        (Join-Path $RepoRoot "data\wa_maverick_stops.sqlite"),
        "Y:\MaverickPilot\osm\wa_maverick_stops.sqlite"
      )
      RelSub = "osm\wa_maverick_stops.sqlite"
      BashDest = "$DataDir/osm/wa_maverick_stops.sqlite"
    }
  )

  foreach ($art in $artifacts) {
    $src = $art.LocalCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($null -eq $src) {
      Write-Warning "  [missing locally] $($art.Label) — skipping"
      continue
    }
    if ($DryRun) {
      Write-Host "  [DryRun] Upload $($art.Label): $src -> $($art.BashDest)"
      continue
    }
    if ($useSmb) {
      $dst = Join-Path $ShareDataRoot $art.RelSub
      New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
      if ((Resolve-Path $src).Path -ne $dst) {
        Copy-Item -Force $src $dst
      }
      Write-Host "  [SMB] $($art.Label) -> $dst" -ForegroundColor Green
    } else {
      & scp @sshArgs $src "${Target}:$($art.BashDest)"
      if ($LASTEXITCODE -ne 0) {
        throw "scp failed for $src (exit $LASTEXITCODE)"
      }
      Write-Host "  [SCP] $($art.Label) -> $($art.BashDest)" -ForegroundColor Green
    }
  }
}

function Start-DockerStack {
  param(
    [string]$DataWinPath,
    [string]$ColdWinPath
  )
  Write-Host "=== Starting 4-container Flywheel v2 Docker Compose stack on $HostName (port $Port) ===" -ForegroundColor Cyan
  Write-Host "  Hot Volume:  $DataWinPath -> /data/maverick"
  Write-Host "  Cold Volume: $ColdWinPath -> /data/cold_routes"
  Write-Host "  Containers:  maverick-control-center, maverick-route-watcher, maverick-sync-scheduler, maverick-teacher-gpu"
  if ($DryRun) {
    Write-Host "  [DryRun] MSYS_NO_PATHCONV=1 docker compose -f docker/docker-compose.flywheel.yml up -d --build (MAVERICK_DATA_DIR=$DataWinPath, MAVERICK_COLD_DIR=$ColdWinPath)"
    return
  }
  $startBash = @"
set -euo pipefail
cd '$ServerBashDir'
export MAVERICK_DATA_DIR='$DataWinPath'
export MAVERICK_COLD_DIR='$ColdWinPath'
export MAVERICK_COMMA_IP='$CommaIp'
MSYS_NO_PATHCONV=1 docker compose -f docker/docker-compose.flywheel.yml up -d --build control-center route-watcher sync-scheduler teacher-gpu
MSYS_NO_PATHCONV=1 docker compose -f docker/docker-compose.flywheel.yml ps
"@
  Invoke-RemoteBash -Script $startBash
}

function Install-Nr200BootWatchdog {
  param(
    [string]$DataWinPath,
    [string]$ColdWinPath
  )
  if ($SkipWatchdog) {
    Write-Host "Skipping nr200 30-second Windows startup watchdog (-SkipWatchdog)." -ForegroundColor Yellow
    return
  }
  Write-Host "=== Installing 30-second Windows startup watchdog ($WatchdogTaskName) on nr200 ===" -ForegroundColor Cyan
  $composeWin = "$DataWinPath/app/docker/docker-compose.flywheel.yml"
  $watchdogPsPath = "$DataWinPath/boot_watchdog.ps1"
  if ($DryRun) {
    Write-Host "  [DryRun] Write $watchdogPsPath (30s startup delay -> docker compose -f $composeWin up -d) and register task '$WatchdogTaskName' on $HostName"
    return
  }

  $watchdogScript = @"
set -euo pipefail
cat > '$DataDir/boot_watchdog.ps1' <<'WDEOF'
Start-Sleep -Seconds 30
`$env:MAVERICK_DATA_DIR = '$DataWinPath'
`$env:MAVERICK_COLD_DIR = '$ColdWinPath'
`$env:MAVERICK_COMMA_IP = '$CommaIp'
for (`$i = 0; `$i -lt 12; `$i++) {
  docker info 2>&1 | Out-Null
  if (`$LASTEXITCODE -eq 0) { break }
  Start-Sleep -Seconds 10
}
docker compose -f '$composeWin' up -d control-center route-watcher sync-scheduler teacher-gpu
WDEOF
cat > '$DataDir/register_boot_watchdog.ps1' <<'REGEOF'
`$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument '-NoProfile -ExecutionPolicy Bypass -File $watchdogPsPath'
`$trigger = New-ScheduledTaskTrigger -AtStartup
`$trigger.Delay = 'PT30S'
`$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName '$WatchdogTaskName' -Action `$action -Trigger `$trigger -Settings `$settings -Description 'Maverick Flywheel v2 30s boot watchdog for Docker Desktop + USB E: cold archive mount' -Force | Out-Null
Write-Output 'WATCHDOG_REGISTERED'
REGEOF
powershell.exe -NoProfile -ExecutionPolicy Bypass -File '$DataWinPath/register_boot_watchdog.ps1'
rm -f '$DataDir/register_boot_watchdog.ps1'
"@
  Invoke-RemoteBash -Script $watchdogScript
}

function Start-NativeStack {
  param(
    [string]$DataWinPath,
    [string]$ColdWinPath
  )
  Write-Host "=== Starting Flywheel Native Python stack on $HostName (port $Port) ===" -ForegroundColor Cyan
  if ($DryRun) {
    Write-Host "  [DryRun] Start native control_center (:8095), route_watcher, sync_daemon, and teacher_daemon under $ServerBashDir"
    return
  }
  $startBash = @"
set -euo pipefail
cd '$ServerBashDir'
PY=`$(command -v python || command -v python3)
export PYTHONPATH='$ServerBashDir'
export MAVERICK_FLYWHEEL_HOT_ROOT='$DataWinPath'
export MAVERICK_FLYWHEEL_COLD_ROOT='$ColdWinPath'
export MAVERICK_COMMA_IP='$CommaIp'
mkdir -p '$DataDir/logs'
nohup "`$PY" -m flywheel.control_center --host 0.0.0.0 --port $Port --hot-root '$DataWinPath' --init-dirs >> '$DataDir/logs/control_center.log' 2>&1 &
nohup "`$PY" -m flywheel.route_watcher --interval 300 --comma-ip '$CommaIp' --hot-root '$DataWinPath' --cold-root '$ColdWinPath' >> '$DataDir/logs/route_watcher.log' 2>&1 &
nohup "`$PY" -m flywheel.sync_daemon --poll-interval 30 --hot-root '$DataWinPath' --comma-ip '$CommaIp' >> '$DataDir/logs/sync_daemon.log' 2>&1 &
nohup "`$PY" -m flywheel.teacher_daemon --interval 60 --hot-root '$DataWinPath' --worker-id nr200-rtx4060-teacher >> '$DataDir/logs/teacher_daemon.log' 2>&1 &
sleep 1
echo "Native Flywheel v2 processes launched."
"@
  Invoke-RemoteBash -Script $startBash
}

function Verify-ControlCenterHealth {
  $url = "http://${HostName}:${Port}/health"
  Write-Host "=== Verifying Control Center health at $url ===" -ForegroundColor Cyan
  if ($DryRun) {
    Write-Host "  [DryRun] GET $url"
    return
  }
  $deadline = (Get-Date).AddSeconds(45)
  while ((Get-Date) -lt $deadline) {
    try {
      $resp = Invoke-WebRequest -Uri $url -TimeoutSec 3 -UseBasicParsing
      if ($resp.StatusCode -eq 200) {
        Write-Host "  [OK] $url responded HTTP 200: $($resp.Content)" -ForegroundColor Green
        return
      }
    } catch {
      Start-Sleep -Seconds 2
    }
  }
  throw "Control Center did not become healthy at $url within 45 seconds."
}

Require-Command "ssh"
Require-Command "scp"

if ($DryRun) {
  $selectedMode = if ($Mode -eq "Auto") { "Docker (or Native fallback)" } else { $Mode }
  Write-Host "[DryRun] Target=$Target Mode=$selectedMode Share=$RemoteShareDir BashDir=$ServerBashDir HotDir=$DataDir ColdDir=$ColdDir Port=$Port" -ForegroundColor Yellow
  Sync-RepoToServer
  Sync-BaselineArtifacts
  if ($Mode -eq "Native") {
    Start-NativeStack -DataWinPath "F:/MaverickPilot" -ColdWinPath "E:/MaverickPilot/routes"
  } else {
    Start-DockerStack -DataWinPath "F:/MaverickPilot" -ColdWinPath "E:/MaverickPilot/routes"
    Install-Nr200BootWatchdog -DataWinPath "F:/MaverickPilot" -ColdWinPath "E:/MaverickPilot/routes"
  }
  Verify-ControlCenterHealth
  exit 0
}

$caps = Probe-ServerCapabilities
Write-Host ("  Detected on nr200: docker={0} compose={1} python='{2}' hotWin='{3}' coldWin='{4}' hotReady={5} coldReady={6}" -f $caps.docker, $caps.compose, $caps.python, $caps.data_win, $caps.cold_win, $caps.data_ready, $caps.cold_ready)

if ($caps.data_ready -ne 1) {
  throw "Hot data directory '$DataDir' is not accessible on $HostName."
}

$resolvedMode = $Mode
if ($resolvedMode -eq "Auto") {
  if ($caps.docker -eq 1 -and $caps.compose -eq 1) {
    $resolvedMode = "Docker"
  } elseif (-not [string]::IsNullOrWhiteSpace($caps.python)) {
    $resolvedMode = "Native"
  } else {
    throw "Neither Docker Compose nor Python was found on $HostName."
  }
}
Write-Host "Selected deployment mode: $resolvedMode (Control Center port $Port; port 8088 left free for QuantPod)" -ForegroundColor Green

Sync-RepoToServer
Sync-BaselineArtifacts

if ($resolvedMode -eq "Docker") {
  Start-DockerStack -DataWinPath $caps.data_win -ColdWinPath $caps.cold_win
  Install-Nr200BootWatchdog -DataWinPath $caps.data_win -ColdWinPath $caps.cold_win
} else {
  Start-NativeStack -DataWinPath $caps.data_win -ColdWinPath $caps.cold_win
}

Verify-ControlCenterHealth
Write-Host ""
Write-Host "Maverick Flywheel v2 (4 containers + RTX 4060 Teacher) is LIVE:" -ForegroundColor Cyan
Write-Host "  LAN IP:   http://${HostName}:${Port}" -ForegroundColor Cyan
Write-Host "  mDNS:     http://nr200.local:${Port}" -ForegroundColor Cyan
Write-Host "  Meshnet:  http://100.73.208.174:${Port}" -ForegroundColor Cyan
Write-Host "  RTX 5080 jobs endpoint:      GET  http://${HostName}:${Port}/api/train/jobs/next" -ForegroundColor Cyan
Write-Host "  RTX 5080 model registration: POST http://${HostName}:${Port}/api/models/register" -ForegroundColor Cyan
Write-Host "  RTX 5080 approved dataset:   GET  http://${HostName}:${Port}/api/dataset/approved" -ForegroundColor Cyan
