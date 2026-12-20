<#
.SYNOPSIS
  Deploy Maverick Continuous Self-Improving Flywheel to always-on server nr200 (freez@192.168.86.58).

.DESCRIPTION
  Deploys the Maverick Flywheel stack to nr200 (Windows + Git Bash SSH + Docker Compose,
  where /e/MaverickPilot is shared over SMB as Z:\MaverickPilot). Uses port 8095
  (leaving port 8088 free for QuantPod on nr200).

  Architectural invariant: nr200 is the SOLE owner of E:\MaverickPilot\flywheel.sqlite
  (/data/maverick/flywheel.sqlite). The RTX 5080 gaming PC reads static exported datasets
  from Z:\MaverickPilot\dataset\ and registers newly trained ONNX models over HTTP via
  POST http://192.168.86.58:8095/api/models/register (never opening SQLite over SMB!).

.PARAMETER HostName
  LAN IP or hostname of nr200 (default: 192.168.86.58).

.PARAMETER User
  SSH username on nr200 (default: freez).

.PARAMETER Mode
  Auto   - Prefer Docker Compose when `docker info` succeeds on nr200; otherwise Native Python.
  Docker - Deploy via `docker compose -f docker/docker-compose.flywheel.yml up -d --build`.
  Native - Deploy via native Python on nr200.

.PARAMETER RemoteShareDir
  Local SMB mount path pointing at nr200's app folder (default: Z:\MaverickPilot\app).
  Falls back to SCP/tar over SSH if the SMB share is not mounted.

.PARAMETER ServerBashDir
  Git Bash path to the app folder on nr200 (default: /e/MaverickPilot/app).

.PARAMETER DataDir
  Git Bash path to the shared MaverickPilot data folder on nr200 (default: /e/MaverickPilot).

.PARAMETER CommaIp
  LAN IP of the comma four (default: 192.168.86.128).

.PARAMETER Port
  Control Center HTTP port on nr200 (default: 8095; port 8088 is reserved for QuantPod).

.PARAMETER Branch
  Git branch being deployed (default: maverick-anticipate).

.PARAMETER SshKey
  Optional path to SSH private key (uses default passwordless SSH agent/config if omitted).

.PARAMETER SkipArtifacts
  Skip copying local baseline yolo11n_192x384_fp32.onnx and wa_maverick_stops.sqlite.

.PARAMETER DryRun
  Print deployment steps without modifying nr200.

.EXAMPLE
  .\scripts\deploy_nr200.ps1

.EXAMPLE
  .\scripts\deploy_nr200.ps1 -Mode Docker -HostName 192.168.86.58 -User freez
#>
[CmdletBinding()]
param(
  [string]$HostName = "192.168.86.58",

  [string]$User = "freez",

  [ValidateSet("Auto", "Docker", "Native")]
  [string]$Mode = "Auto",

  [string]$RemoteShareDir = "Z:\MaverickPilot\app",

  [string]$ServerBashDir = "/e/MaverickPilot/app",

  [string]$DataDir = "/e/MaverickPilot",

  [string]$CommaIp = "192.168.86.128",

  [ValidateRange(1024, 65535)]
  [int]$Port = 8095,

  [string]$Branch = "maverick-anticipate",

  [string]$SshKey = "",

  [switch]$SkipArtifacts,

  [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Target = "${User}@${HostName}"
$ShareDataRoot = Split-Path -Parent $RemoteShareDir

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
DATA_WIN=$(cygpath -m "$DATA_ROOT" 2>/dev/null || echo "$DATA_ROOT")
mkdir -p "$DATA_ROOT" 2>/dev/null || true
DATA_READY=0
[ -d "$DATA_ROOT" ] && DATA_READY=1
printf '{"docker":%s,"compose":%s,"python":"%s","data_win":"%s","data_ready":%s}\n' \
  "$HAS_DOCKER" "$HAS_COMPOSE" "$PY_PATH" "$DATA_WIN" "$DATA_READY"
'@
  $probeScript = $probeScript.Replace("__DATA_DIR__", $DataDir)
  $raw = (Invoke-RemoteBash -Script $probeScript | Select-Object -Last 1).Trim()
  return ($raw | ConvertFrom-Json)
}

function Sync-RepoToServer {
  Write-Host "=== Syncing repo ($Branch) to $HostName ($ServerBashDir) ===" -ForegroundColor Cyan

  $shareDrive = [System.IO.Path]::GetPathRoot($RemoteShareDir)
  $useSmb = (-not [string]::IsNullOrWhiteSpace($shareDrive)) -and (Test-Path $shareDrive)

  if ($DryRun) {
    if ($useSmb) {
      Write-Host "  [DryRun] Fast SMB sync $RepoRoot -> $RemoteShareDir (and initialize $ShareDataRoot subdirs)"
    } else {
      Write-Host "  [DryRun] SCP git archive -> ${Target}:${ServerBashDir}"
    }
    return
  }

  $prepBash = @"
set -euo pipefail
mkdir -p '$ServerBashDir' '$DataDir' '$DataDir/inbox' '$DataDir/mined' '$DataDir/dataset' '$DataDir/models' '$DataDir/osm' '$DataDir/routes' '$DataDir/logs' '$DataDir/worktrees'
"@
  Invoke-RemoteBash -Script $prepBash | Out-Null

  if ($useSmb) {
    Write-Host "  Using fast SMB share: $RemoteShareDir" -ForegroundColor Green
    New-Item -ItemType Directory -Force -Path $RemoteShareDir | Out-Null

    # Mirror core repo directories cleanly via robocopy (excludes local routes/data/models/caches)
    foreach ($subDir in @("flywheel", "bluepilot", "openpilot", "docker", "scripts", "tools", ".github")) {
      $srcSub = Join-Path $RepoRoot $subDir
      if (-not (Test-Path $srcSub)) { continue }
      $dstSub = Join-Path $RemoteShareDir $subDir
      & robocopy $srcSub $dstSub /MIR /XD __pycache__ .pytest_cache node_modules /XF *.pyc *.pyo /NFL /NDL /NJH /NJS /NP | Out-Null
      if ($LASTEXITCODE -ge 8) {
        throw "robocopy failed for $subDir (exit $LASTEXITCODE)"
      }
    }
    foreach ($topFile in @("BPVERSION", "pyproject.toml", "AGENTS.md")) {
      $srcFile = Join-Path $RepoRoot $topFile
      if (Test-Path $srcFile) {
        Copy-Item -Force $srcFile (Join-Path $RemoteShareDir $topFile)
      }
    }
    Write-Host "  [OK] Synced app files via SMB to $RemoteShareDir" -ForegroundColor Green
    return
  }

  # Fallback when Z:\ SMB share is not mounted: archive tracked tree and upload via scp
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
  Write-Host "=== Syncing baseline ONNX model & WA OSM index to $DataDir ===" -ForegroundColor Cyan

  $shareDrive = [System.IO.Path]::GetPathRoot($RemoteShareDir)
  $useSmb = (-not [string]::IsNullOrWhiteSpace($shareDrive)) -and (Test-Path $shareDrive)
  $sshArgs = Get-SshArgs

  $artifacts = @(
    @{
      Label = "Stage-1 YOLO11n 192x384 ONNX"
      LocalCandidates = @(
        (Join-Path $RepoRoot "models\yolo11n_192x384_fp32.onnx"),
        "D:\MaverickPilot\models\yolo11n_192x384_fp32.onnx"
      )
      RelSub = "models\yolo11n_192x384_fp32.onnx"
      BashDest = "$DataDir/models/yolo11n_192x384_fp32.onnx"
    },
    @{
      Label = "Washington OSM SQLite Index"
      LocalCandidates = @(
        (Join-Path $RepoRoot "data\wa_maverick_stops.sqlite"),
        "D:\MaverickPilot\osm\wa_maverick_stops.sqlite"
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
  param([string]$DataWinPath)
  Write-Host "=== Starting Flywheel Docker Compose stack on $HostName (port $Port) ===" -ForegroundColor Cyan
  if ($DryRun) {
    Write-Host "  [DryRun] docker compose -f docker/docker-compose.flywheel.yml up -d --build (MAVERICK_DATA_DIR=$DataWinPath)"
    return
  }
  $startBash = @"
set -euo pipefail
export MSYS_NO_PATHCONV=1
cd '$ServerBashDir'
export MAVERICK_DATA_DIR='$DataWinPath'
export MAVERICK_COMMA_IP='$CommaIp'
docker compose -f docker/docker-compose.flywheel.yml up -d --build
docker compose -f docker/docker-compose.flywheel.yml ps
"@
  Invoke-RemoteBash -Script $startBash
}

function Start-NativeStack {
  param([string]$DataWinPath)
  Write-Host "=== Starting Flywheel Native Python stack on $HostName (port $Port) ===" -ForegroundColor Cyan
  if ($DryRun) {
    Write-Host "  [DryRun] Start native control_center (:8095), route_watcher, and sync_daemon under $ServerBashDir"
    return
  }
  $startBash = @"
set -euo pipefail
cd '$ServerBashDir'
PY=`$(command -v python || command -v python3)
export PYTHONPATH='$ServerBashDir'
export MAVERICK_FLYWHEEL_HOT_ROOT='$DataWinPath'
export MAVERICK_FLYWHEEL_COLD_ROOT='$DataWinPath/routes'
export MAVERICK_COMMA_IP='$CommaIp'
mkdir -p '$DataDir/logs'
nohup "`$PY" -m flywheel.control_center --host 0.0.0.0 --port $Port --hot-root '$DataWinPath' --init-dirs >> '$DataDir/logs/control_center.log' 2>&1 &
nohup "`$PY" -m flywheel.route_watcher --interval 300 --comma-ip '$CommaIp' --hot-root '$DataWinPath' --cold-root '$DataWinPath/routes' >> '$DataDir/logs/route_watcher.log' 2>&1 &
nohup "`$PY" -m flywheel.sync_daemon --poll-interval 30 --hot-root '$DataWinPath' --comma-ip '$CommaIp' >> '$DataDir/logs/sync_daemon.log' 2>&1 &
sleep 1
echo "Native Flywheel processes launched."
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
  $deadline = (Get-Date).AddSeconds(35)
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
  throw "Control Center did not become healthy at $url within 35 seconds."
}

Require-Command "ssh"
Require-Command "scp"

if ($DryRun) {
  $selectedMode = if ($Mode -eq "Auto") { "Docker (or Native fallback)" } else { $Mode }
  Write-Host "[DryRun] Target=$Target Mode=$selectedMode Share=$RemoteShareDir BashDir=$ServerBashDir DataDir=$DataDir Port=$Port" -ForegroundColor Yellow
  Sync-RepoToServer
  Sync-BaselineArtifacts
  if ($Mode -eq "Native") { Start-NativeStack -DataWinPath "E:/MaverickPilot" } else { Start-DockerStack -DataWinPath "E:/MaverickPilot" }
  Verify-ControlCenterHealth
  exit 0
}

$caps = Probe-ServerCapabilities
Write-Host ("  Detected on nr200: docker={0} compose={1} python='{2}' dataWin='{3}' ready={4}" -f $caps.docker, $caps.compose, $caps.python, $caps.data_win, $caps.data_ready)

if ($caps.data_ready -ne 1) {
  throw "Data directory '$DataDir' is not accessible on $HostName."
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
  Start-DockerStack -DataWinPath $caps.data_win
} else {
  Start-NativeStack -DataWinPath $caps.data_win
}

Verify-ControlCenterHealth
Write-Host ""
Write-Host "Maverick Flywheel is LIVE on http://${HostName}:${Port}" -ForegroundColor Cyan
Write-Host "RTX 5080 remote registration endpoint: POST http://${HostName}:${Port}/api/models/register" -ForegroundColor Cyan
Write-Host "RTX 5080 approved dataset manifest:   GET  http://${HostName}:${Port}/api/dataset/approved" -ForegroundColor Cyan
