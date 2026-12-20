<#
.SYNOPSIS
  Maverick Continuous Self-Improving Flywheel — Windows Directory & Task Scheduler Setup.

.DESCRIPTION
  Initializes Hot SSD (D:\MaverickPilot\) and Cold Archive (Z:\MaverickPilot\routes\)
  directories and installs, inspects, or removes the 4 Windows Task Scheduler jobs for
  the Maverick Anticipatory Pilot Flywheel, or launches the local Web Control Center (:8095).

.PARAMETER Action
  Install   - Create Hot/Cold directories and register the 4 Windows Scheduled Tasks.
  Status    - Show task schedules, last run results, disk free space, and Control Center status.
  Uninstall - Remove the 4 Maverick Flywheel Scheduled Tasks (preserves all data on D:\ and Z:\).
  LaunchUI  - Start the local Maverick Flywheel Web Control Center at http://localhost:8095.

.PARAMETER HotRoot
  Hot SSD workspace root (default: D:\MaverickPilot).

.PARAMETER ColdRoutesRoot
  Cold archive root for hard-case Maverick routes (default: Z:\MaverickPilot\routes).

.PARAMETER PythonExe
  Full path to python.exe (auto-resolved from PATH if omitted).

.PARAMETER Port
  Port for the local Web Control Center (default: 8095).

.PARAMETER CommaIp
  Comma four LAN IP passed to flywheel tasks when needed (default: 192.168.86.128).

.PARAMETER OpenBrowser
  When used with -Action LaunchUI, opens http://localhost:<Port> in the default browser.

.PARAMETER DryRun
  Print planned directory creation and Task Scheduler registrations without modifying the system.

.EXAMPLE
  .\scripts\setup_flywheel_tasks.ps1 -Action Install

.EXAMPLE
  .\scripts\setup_flywheel_tasks.ps1 -Action Status

.EXAMPLE
  .\scripts\setup_flywheel_tasks.ps1 -Action LaunchUI -OpenBrowser
#>
[CmdletBinding()]
param(
  [ValidateSet("Install", "Status", "Uninstall", "LaunchUI")]
  [string]$Action = "Status",

  [string]$HotRoot = "D:\MaverickPilot",

  [string]$ColdRoutesRoot = "Z:\MaverickPilot\routes",

  [string]$PythonExe = "",

  [ValidateRange(1024, 65535)]
  [int]$Port = 8095,

  [string]$CommaIp = "192.168.86.128",

  [switch]$OpenBrowser,

  [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$TaskNames = @(
  "Maverick-RouteWatcher-5m",
  "Maverick-NightOwl-Train-2AM",
  "Maverick-BluePilotSync-Weekly",
  "Maverick-OSMRefresh-Monthly"
)

function Resolve-PythonPath {
  param([string]$Requested)
  if (-not [string]::IsNullOrWhiteSpace($Requested)) {
    if (-not (Test-Path $Requested)) {
      throw "Specified PythonExe not found: $Requested"
    }
    return (Resolve-Path $Requested).Path
  }
  $cmd = Get-Command python -ErrorAction SilentlyContinue
  if ($null -eq $cmd) {
    throw "python.exe was not found in PATH. Pass -PythonExe <path>."
  }
  return $cmd.Source
}

function Initialize-FlywheelDirectories {
  $hotSubdirs = @(
    $HotRoot,
    (Join-Path $HotRoot "inbox"),
    (Join-Path $HotRoot "mined"),
    (Join-Path $HotRoot "dataset"),
    (Join-Path $HotRoot "dataset\images"),
    (Join-Path $HotRoot "dataset\labels"),
    (Join-Path $HotRoot "models"),
    (Join-Path $HotRoot "osm"),
    (Join-Path $HotRoot "logs")
  )

  Write-Host "=== Initializing Flywheel Storage Directories ===" -ForegroundColor Cyan
  foreach ($dir in $hotSubdirs) {
    $driveRoot = [System.IO.Path]::GetPathRoot($dir)
    if (-not [string]::IsNullOrWhiteSpace($driveRoot) -and -not (Test-Path $driveRoot)) {
      Write-Warning "Drive $driveRoot is not available; skipping $dir"
      continue
    }
    if ($DryRun) {
      Write-Host "  [DryRun] Ensure directory: $dir"
    } else {
      New-Item -ItemType Directory -Force -Path $dir | Out-Null
      Write-Host "  [OK] $dir" -ForegroundColor Green
    }
  }

  $coldDrive = [System.IO.Path]::GetPathRoot($ColdRoutesRoot)
  if (-not [string]::IsNullOrWhiteSpace($coldDrive) -and -not (Test-Path $coldDrive)) {
    Write-Warning "Cold archive drive $coldDrive is not mounted; skipping $ColdRoutesRoot"
  } elseif ($DryRun) {
    Write-Host "  [DryRun] Ensure cold archive: $ColdRoutesRoot"
  } else {
    New-Item -ItemType Directory -Force -Path $ColdRoutesRoot | Out-Null
    Write-Host "  [OK] $ColdRoutesRoot" -ForegroundColor Green
  }
}

function Register-FlywheelTask {
  param(
    [string]$TaskName,
    [string]$Description,
    [string]$PyPath,
    [string]$ModuleArgs,
    [string]$LogFile,
    [object]$Trigger
  )

  $escapedRepo = $RepoRoot.Replace('"', '\"')
  $escapedLog = $LogFile.Replace('"', '\"')
  $cmdLine = "/c set PYTHONPATH=$escapedRepo&& `"$PyPath`" $ModuleArgs >> `"$escapedLog`" 2>&1"

  if ($DryRun) {
    Write-Host "  [DryRun] Register task '$TaskName': cmd.exe $cmdLine"
    return
  }

  $actionObj = New-ScheduledTaskAction -Execute "cmd.exe" -Argument $cmdLine -WorkingDirectory $RepoRoot
  $settingsObj = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 4)

  Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $actionObj `
    -Trigger $Trigger `
    -Settings $settingsObj `
    -Description $Description `
    -Force | Out-Null

  Write-Host "  [OK] Registered task: $TaskName" -ForegroundColor Green
}

function Invoke-Install {
  $pyPath = Resolve-PythonPath -Requested $PythonExe
  Write-Host "Using Python: $pyPath" -ForegroundColor Cyan
  Write-Host "Repo root:    $RepoRoot" -ForegroundColor Cyan

  Initialize-FlywheelDirectories

  $logsDir = Join-Path $HotRoot "logs"
  Write-Host ""
  Write-Host "=== Registering Windows Task Scheduler Jobs ===" -ForegroundColor Cyan

  # 1. CPU-only LAN route watcher every 5 minutes
  $watcherTrigger = New-ScheduledTaskTrigger `
    -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes 5) `
    -RepetitionDuration (New-TimeSpan -Days 3650)
  Register-FlywheelTask `
    -TaskName "Maverick-RouteWatcher-5m" `
    -Description "Maverick Flywheel: CPU-only LAN watcher pulling new comma four routes when V >= 12.40V" `
    -PyPath $pyPath `
    -ModuleArgs "-m flywheel.route_watcher --once --comma-ip $CommaIp" `
    -LogFile (Join-Path $logsDir "route_watcher.log") `
    -Trigger $watcherTrigger

  # 2. RTX 5080 Night Owl Teacher + Student training (2:00 AM daily, guarded by gpu_work.lock)
  $nightOwlTrigger = New-ScheduledTaskTrigger -Daily -At "02:00"
  Register-FlywheelTask `
    -TaskName "Maverick-NightOwl-Train-2AM" `
    -Description "Maverick Flywheel: RTX 5080 Night Owl teacher/student training with polite gpu_work.lock" `
    -PyPath $pyPath `
    -ModuleArgs "-m flywheel.teacher_trainer --mode night-owl" `
    -LogFile (Join-Path $logsDir "night_owl_train.log") `
    -Trigger $nightOwlTrigger

  # 3. Weekly BluePilot bp-current upstream sync & isolated test-branch verification (Sunday 3:30 AM)
  $syncTrigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Sunday -At "03:30"
  Register-FlywheelTask `
    -TaskName "Maverick-BluePilotSync-Weekly" `
    -Description "Maverick Flywheel: Weekly upstream BluePilotDev/bluepilot bp-current sync & test suite" `
    -PyPath $pyPath `
    -ModuleArgs "-m flywheel.bluepilot_sync" `
    -LogFile (Join-Path $logsDir "bluepilot_sync.log") `
    -Trigger $syncTrigger

  # 4. Monthly Washington Geofabrik OSM PBF refresh (1st of month, 4:00 AM) via schtasks monthly trigger
  $osmLog = Join-Path $logsDir "osm_refresh.log"
  if ($DryRun) {
    Write-Host "  [DryRun] Register monthly task 'Maverick-OSMRefresh-Monthly' (1st @ 04:00)"
  } else {
    $osmScript = Join-Path $HotRoot "run_osm_refresh.cmd"
    $osmBody = "@echo off`r`ncd /d `"$RepoRoot`"`r`nset PYTHONPATH=$RepoRoot`r`n`"$pyPath`" -m flywheel.osm_refresh --comma-ip $CommaIp >> `"$osmLog`" 2>&1`r`n"
    Set-Content -Path $osmScript -Value $osmBody -Encoding ASCII
    & schtasks.exe /Create /F /SC MONTHLY /D 1 /ST 04:00 /TN "Maverick-OSMRefresh-Monthly" /TR "`"$osmScript`"" | Out-Null
    if ($LASTEXITCODE -ne 0) {
      throw "schtasks.exe failed creating Maverick-OSMRefresh-Monthly (exit $LASTEXITCODE)"
    }
    Write-Host "  [OK] Registered task: Maverick-OSMRefresh-Monthly" -ForegroundColor Green
  }

  Write-Host ""
  Write-Host "Install complete. Run '.\scripts\setup_flywheel_tasks.ps1 -Action Status' to inspect." -ForegroundColor Cyan
}

function Invoke-Status {
  Write-Host "=== Maverick Flywheel Status ===" -ForegroundColor Cyan
  Write-Host "Repo Root:  $RepoRoot"
  Write-Host "Hot SSD:    $HotRoot"
  Write-Host "Cold Vault: $ColdRoutesRoot"
  Write-Host ""

  Write-Host "--- Storage Free Space ---" -ForegroundColor Cyan
  foreach ($labelPath in @(@("Hot SSD", $HotRoot), @("Cold Archive", $ColdRoutesRoot))) {
    $label = $labelPath[0]
    $path = $labelPath[1]
    $driveLetter = ([System.IO.Path]::GetPathRoot($path)).TrimEnd("\", ":")
    $psDrive = Get-PSDrive -Name $driveLetter -ErrorAction SilentlyContinue
    $exists = Test-Path $path
    if ($null -ne $psDrive) {
      $freeGb = [Math]::Round($psDrive.Free / 1GB, 1)
      $usedGb = [Math]::Round($psDrive.Used / 1GB, 1)
      Write-Host ("  {0,-14} {1,-28} exists={2,-5} free={3,7} GB  used={4,7} GB" -f $label, $path, $exists, $freeGb, $usedGb)
    } else {
      Write-Host ("  {0,-14} {1,-28} drive not mounted" -f $label, $path) -ForegroundColor Yellow
    }
  }

  Write-Host ""
  Write-Host "--- Windows Scheduled Tasks ---" -ForegroundColor Cyan
  foreach ($name in $TaskNames) {
    $task = Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
    if ($null -eq $task) {
      Write-Host ("  {0,-32} NOT INSTALLED" -f $name) -ForegroundColor Yellow
      continue
    }
    $info = Get-ScheduledTaskInfo -TaskName $name -ErrorAction SilentlyContinue
    $nextRun = if ($null -ne $info -and $info.NextRunTime) { $info.NextRunTime.ToString("yyyy-MM-dd HH:mm") } else { "-" }
    $lastRun = if ($null -ne $info -and $info.LastRunTime -and $info.LastRunTime.Year -gt 1999) { $info.LastRunTime.ToString("yyyy-MM-dd HH:mm") } else { "never" }
    $lastRes = if ($null -ne $info) { $info.LastTaskResult } else { "-" }
    Write-Host ("  {0,-32} state={1,-10} next={2,-17} last={3,-17} rc={4}" -f $name, $task.State, $nextRun, $lastRun, $lastRes)
  }

  Write-Host ""
  Write-Host "--- Control Center (http://localhost:$Port) ---" -ForegroundColor Cyan
  try {
    $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 2 -UseBasicParsing
    Write-Host "  ONLINE (HTTP $($resp.StatusCode))" -ForegroundColor Green
  } catch {
    Write-Host "  OFFLINE (start with: .\scripts\setup_flywheel_tasks.ps1 -Action LaunchUI)" -ForegroundColor Yellow
  }
}

function Invoke-Uninstall {
  Write-Host "=== Uninstalling Maverick Flywheel Scheduled Tasks ===" -ForegroundColor Cyan
  foreach ($name in $TaskNames) {
    $task = Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
    if ($null -eq $task) {
      Write-Host "  [skip] $name (not installed)"
      continue
    }
    if ($DryRun) {
      Write-Host "  [DryRun] Unregister task: $name"
    } else {
      Unregister-ScheduledTask -TaskName $name -Confirm:$false
      Write-Host "  [OK] Removed task: $name" -ForegroundColor Green
    }
  }
  Write-Host "Data on $HotRoot and $ColdRoutesRoot was preserved." -ForegroundColor Cyan
}

function Invoke-LaunchUI {
  $pyPath = Resolve-PythonPath -Requested $PythonExe
  $url = "http://localhost:$Port"
  Write-Host "=== Launching Maverick Flywheel Control Center at $url ===" -ForegroundColor Cyan
  if ($DryRun) {
    Write-Host "  [DryRun] $pyPath -m flywheel.control_center --port $Port"
    return
  }
  if ($OpenBrowser) {
    Start-Process $url
  }
  $prevPyPath = $env:PYTHONPATH
  try {
    $env:PYTHONPATH = $RepoRoot
    Push-Location $RepoRoot
    & $pyPath -m flywheel.control_center --port $Port
    if ($LASTEXITCODE -ne 0) {
      throw "Control Center exited with code $LASTEXITCODE"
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
  "LaunchUI"  { Invoke-LaunchUI }
}
