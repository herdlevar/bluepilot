<#
.SYNOPSIS
  Install, inspect, run, or uninstall the Windows Task Scheduler RTX 5080 Outbound Worker (`MaverickRTX5080Worker`).

.DESCRIPTION
  Registers `MaverickRTX5080Worker` on Jared's gaming PC (RTX 5080 16 GB) to run at logon
  and automatically restart on failure. The worker communicates strictly over outbound HTTP
  with nr200 (http://192.168.86.58:8095), NEVER opens SQLite over SMB, and acquires the
  shared polite GPU lock (`gpu_work.lock` + Doomsday miner pause) before touching the GPU.

  Python auto-selection prefers an interpreter where `torch.cuda.is_available() == True`
  (e.g. system Python with `torch+cu128` for RTX 5080 Blackwell sm_120), falling back to
  `.venv-bench\Scripts\python.exe` only if no CUDA-enabled Python interpreter is found.

.PARAMETER Action
  Install   - Register/update the `MaverickRTX5080Worker` Windows Scheduled Task (AtLogOn + restart on failure).
  Status    - Show task state, selected CUDA Python interpreter, GPU lock status, and nr200 connectivity.
  Uninstall - Remove the `MaverickRTX5080Worker` scheduled task (preserves all models and logs).
  RunOnce   - Execute a single outbound poll/heartbeat cycle interactively (`--once`).

.PARAMETER Nr200Url
  Primary nr200 Control Center URL (default: http://192.168.86.58:8095).

.PARAMETER HotRoot
  Windows SMB path for static images & model staging (default: Y:\MaverickPilot).

.PARAMETER PythonExe
  Explicit python.exe path. If omitted, automatically selects a CUDA-enabled Python interpreter.

.PARAMETER PollInterval
  Polling interval in seconds (default: 60).

.PARAMETER WorkerId
  Worker identifier reported to nr200 (default: pc-rtx5080-trainer).

.PARAMETER GpuLockFile
  Shared polite GPU lock file path (default: C:\Users\Jared\Documents\Projects\wow-shorts-pipeline\config\gpu_work.lock).

.PARAMETER DryRun
  Print planned task registration/removal actions without modifying Task Scheduler.

.EXAMPLE
  .\scripts\setup_rtx5080_worker.ps1 -Action Install

.EXAMPLE
  .\scripts\setup_rtx5080_worker.ps1 -Action Status

.EXAMPLE
  .\scripts\setup_rtx5080_worker.ps1 -Action Uninstall
#>
[CmdletBinding()]
param(
  [ValidateSet("Install", "Status", "Uninstall", "RunOnce")]
  [string]$Action = "Status",

  [string]$Nr200Url = "http://192.168.86.58:8095",

  [string]$HotRoot = "Y:\MaverickPilot",

  [string]$PythonExe = "",

  [ValidateRange(10, 3600)]
  [int]$PollInterval = 60,

  [string]$WorkerId = "pc-rtx5080-trainer",

  [string]$GpuLockFile = "C:\Users\Jared\Documents\Projects\wow-shorts-pipeline\config\gpu_work.lock",

  [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$TaskName = "MaverickRTX5080Worker"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$LocalStateDir = Join-Path $env:LOCALAPPDATA "MaverickPilot"
$LauncherPyw = Join-Path $LocalStateDir "run_rtx5080_worker.pyw"
$LogFile = Join-Path $LocalStateDir "rtx5080_worker.log"

function Test-PythonHasCuda {
  param([string]$CandidateExe)
  if ([string]::IsNullOrWhiteSpace($CandidateExe) -or -not (Test-Path $CandidateExe)) {
    return $false
  }
  try {
    $out = & $CandidateExe -c "import torch; print('CUDA_OK' if torch.cuda.is_available() else 'CUDA_NO')" 2>$null
    if ($LASTEXITCODE -eq 0 -and ($out -join "`n") -match "CUDA_OK") {
      return $true
    }
  } catch {
    return $false
  }
  return $false
}

function Resolve-CudaPythonPath {
  param([string]$Requested)
  if (-not [string]::IsNullOrWhiteSpace($Requested)) {
    if (-not (Test-Path $Requested)) {
      throw "Specified PythonExe not found: $Requested"
    }
    $resolved = (Resolve-Path $Requested).Path
    $hasCuda = Test-PythonHasCuda -CandidateExe $resolved
    return [PSCustomObject]@{ Path = $resolved; HasCuda = $hasCuda }
  }

  $candidates = New-Object System.Collections.Generic.List[string]
  $pathPy = Get-Command python -ErrorAction SilentlyContinue
  if ($null -ne $pathPy -and -not [string]::IsNullOrWhiteSpace($pathPy.Source)) {
    $candidates.Add($pathPy.Source)
  }
  foreach ($ver in @("Python313", "Python312", "Python311")) {
    $userPy = Join-Path $env:LOCALAPPDATA "Programs\Python\$ver\python.exe"
    if ((Test-Path $userPy) -and (-not $candidates.Contains($userPy))) {
      $candidates.Add($userPy)
    }
  }
  $venvPy = Join-Path $RepoRoot ".venv-bench\Scripts\python.exe"
  if ((Test-Path $venvPy) -and (-not $candidates.Contains($venvPy))) {
    $candidates.Add($venvPy)
  }

  foreach ($cand in $candidates) {
    if (Test-PythonHasCuda -CandidateExe $cand) {
      return [PSCustomObject]@{ Path = (Resolve-Path $cand).Path; HasCuda = $true }
    }
  }

  if (Test-Path $venvPy) {
    return [PSCustomObject]@{ Path = (Resolve-Path $venvPy).Path; HasCuda = $false }
  }
  if ($candidates.Count -gt 0) {
    return [PSCustomObject]@{ Path = (Resolve-Path $candidates[0]).Path; HasCuda = $false }
  }
  throw "No Python interpreter found. Install Python with CUDA PyTorch or pass -PythonExe <path>."
}

function Invoke-Install {
  $pyInfo = Resolve-CudaPythonPath -Requested $PythonExe
  $pyDir = Split-Path -Parent $pyInfo.Path
  $pythonwCandidate = Join-Path $pyDir "pythonw.exe"
  $launchExe = if (Test-Path $pythonwCandidate) { $pythonwCandidate } else { $pyInfo.Path }
  $isWindowless = ($launchExe -like "*pythonw.exe")

  Write-Host "=== Installing $TaskName ===" -ForegroundColor Cyan
  Write-Host "  Repo Root:     $RepoRoot"
  Write-Host ("  Python Exe:    {0} (CUDA={1}, Windowless={2})" -f $launchExe, $pyInfo.HasCuda, $isWindowless)
  Write-Host "  nr200 URL:     $Nr200Url"
  Write-Host "  Hot Root:      $HotRoot"
  Write-Host "  GPU Lock File: $GpuLockFile"
  Write-Host "  Launcher:      $LauncherPyw"
  Write-Host "  Log File:      $LogFile"

  if (-not $pyInfo.HasCuda) {
    Write-Warning "Selected Python interpreter reported torch.cuda.is_available() == False; falling back to CPU/venv."
  }

  $pywLines = @(
    "import os, sys, traceback",
    "from pathlib import Path",
    "",
    "REPO_ROOT = r`"$RepoRoot`"",
    "LOG_FILE = Path(r`"$LogFile`")",
    "LOG_FILE.parent.mkdir(parents=True, exist_ok=True)",
    "os.chdir(REPO_ROOT)",
    "if REPO_ROOT not in sys.path:",
    "    sys.path.insert(0, REPO_ROOT)",
    "os.environ[`"PYTHONPATH`"] = REPO_ROOT",
    "os.environ[`"MAVERICK_NR200_URL`"] = r`"$Nr200Url`"",
    "os.environ[`"MAVERICK_FLYWHEEL_HOT_ROOT`"] = r`"$HotRoot`"",
    "os.environ[`"MAVERICK_GPU_LOCK_FILE`"] = r`"$GpuLockFile`"",
    "",
    "with LOG_FILE.open(`"a`", encoding=`"utf-8`", buffering=1) as log_fh:",
    "    sys.stdout = log_fh",
    "    sys.stderr = log_fh",
    "    try:",
    "        from flywheel.rtx5080_worker import main",
    "        rc = main([",
    "            `"--nr200-url`", r`"$Nr200Url`",",
    "            `"--hot-root`", r`"$HotRoot`",",
    "            `"--worker-id`", r`"$WorkerId`",",
    "            `"--poll-interval`", `"$PollInterval`",",
    "        ])",
    "        raise SystemExit(int(rc or 0))",
    "    except BaseException:",
    "        traceback.print_exc()",
    "        log_fh.flush()",
    "        raise"
  )
  $pywBody = ($pywLines -join "`r`n") + "`r`n"

  if ($DryRun) {
    Write-Host "  [DryRun] Write windowless launcher: $LauncherPyw" -ForegroundColor Yellow
    Write-Host "  [DryRun] Register Scheduled Task '$TaskName' using $launchExe (AtLogOn, RestartCount=999, RestartInterval=2m)" -ForegroundColor Yellow
    return
  }

  New-Item -ItemType Directory -Force -Path $LocalStateDir | Out-Null
  Set-Content -Path $LauncherPyw -Value $pywBody -Encoding UTF8

  $taskAction = New-ScheduledTaskAction -Execute $launchExe -Argument "`"$LauncherPyw`"" -WorkingDirectory $RepoRoot
  $taskTrigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
  $taskSettings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -Hidden `
    -MultipleInstances IgnoreNew `
    -RestartCount 999 `
    -RestartInterval (New-TimeSpan -Minutes 2) `
    -ExecutionTimeLimit ([TimeSpan]::Zero)

  Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $taskAction `
    -Trigger $taskTrigger `
    -Settings $taskSettings `
    -Description "Maverick Flywheel v2: Windowless outbound-only RTX 5080 training worker (Night Owl 00:30-06:30 PT + 60s poll, polite gpu_work.lock)" `
    -Force | Out-Null

  Write-Host "  [OK] Registered windowless Windows Scheduled Task: $TaskName" -ForegroundColor Green
  Write-Host "  Start now with: Start-ScheduledTask -TaskName $TaskName" -ForegroundColor Cyan
}

function Invoke-Status {
  $pyInfo = Resolve-CudaPythonPath -Requested $PythonExe
  Write-Host "=== $TaskName Status ===" -ForegroundColor Cyan
  Write-Host ("  Auto-selected Python: {0} (CUDA={1})" -f $pyInfo.Path, $pyInfo.HasCuda)
  Write-Host "  nr200 URL:            $Nr200Url"
  Write-Host "  Hot Root (SMB):       $HotRoot (exists=$(Test-Path $HotRoot))"
  Write-Host "  GPU Lock File:        $GpuLockFile (locked=$(Test-Path $GpuLockFile))"
  Write-Host "  Launcher PYW:         $LauncherPyw (exists=$(Test-Path $LauncherPyw))"

  $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
  if ($null -eq $task) {
    Write-Host "  Task Scheduler:       NOT INSTALLED" -ForegroundColor Yellow
  } else {
    $info = Get-ScheduledTaskInfo -TaskName $TaskName -ErrorAction SilentlyContinue
    $lastRun = if ($null -ne $info -and $info.LastRunTime -and $info.LastRunTime.Year -gt 1999) { $info.LastRunTime.ToString("yyyy-MM-dd HH:mm:ss") } else { "never" }
    $lastRes = if ($null -ne $info) { $info.LastTaskResult } else { "-" }
    Write-Host ("  Task Scheduler:       state={0} lastRun={1} lastResult={2}" -f $task.State, $lastRun, $lastRes) -ForegroundColor Green
  }

  try {
    $resp = Invoke-WebRequest -Uri "$Nr200Url/health" -TimeoutSec 3 -UseBasicParsing
    Write-Host "  nr200 /health:        ONLINE (HTTP $($resp.StatusCode))" -ForegroundColor Green
  } catch {
    Write-Host "  nr200 /health:        UNREACHABLE ($Nr200Url/health)" -ForegroundColor Yellow
  }
}

function Invoke-Uninstall {
  Write-Host "=== Uninstalling $TaskName ===" -ForegroundColor Cyan
  $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
  if ($null -eq $task) {
    Write-Host "  [skip] $TaskName is not installed."
    return
  }
  if ($DryRun) {
    Write-Host "  [DryRun] Stop & unregister scheduled task: $TaskName" -ForegroundColor Yellow
    return
  }
  Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
  Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
  Write-Host "  [OK] Removed scheduled task: $TaskName" -ForegroundColor Green
}

function Invoke-RunOnce {
  $pyInfo = Resolve-CudaPythonPath -Requested $PythonExe
  Write-Host ("=== Running $TaskName single cycle with {0} (CUDA={1}) ===" -f $pyInfo.Path, $pyInfo.HasCuda) -ForegroundColor Cyan
  if ($DryRun) {
    Write-Host "  [DryRun] $($pyInfo.Path) -m flywheel.rtx5080_worker --once --nr200-url $Nr200Url --hot-root $HotRoot --worker-id $WorkerId" -ForegroundColor Yellow
    return
  }
  $prevPyPath = $env:PYTHONPATH
  try {
    $env:PYTHONPATH = $RepoRoot
    $env:MAVERICK_GPU_LOCK_FILE = $GpuLockFile
    Push-Location $RepoRoot
    & $pyInfo.Path -m flywheel.rtx5080_worker --once --nr200-url $Nr200Url --hot-root $HotRoot --worker-id $WorkerId
    if ($LASTEXITCODE -ne 0) {
      throw "rtx5080_worker --once exited with code $LASTEXITCODE"
    }
  } finally {
    Pop-Location
    $env:PYTHONPATH = $prevPyPath
  }
}

switch ($Action) {
  "Install"   { Invoke-Install }
  "Status"    { Invoke-Status }
  "Uninstall" { Invoke-Uninstall }
  "RunOnce"   { Invoke-RunOnce }
}
