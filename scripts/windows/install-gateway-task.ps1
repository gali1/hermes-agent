<#
.SYNOPSIS
    Install the Hermes gateway as a reliable boot-time Scheduled Task.

.DESCRIPTION
    Makes the task behave like a service where it matters:
      * trigger at STARTUP (not logon) so it runs with nobody signed in
      * principal SYSTEM (ServiceAccount) so no password is stored and the task
        survives logoff / reboot without a session
      * RunLevel Highest
      * restart on failure up to 999 times, every 1 minute
      * no execution time limit, start when available, ignore duplicate starts,
        never stop on battery or idle
      * hidden

    It also disables the legacy `HermesGateway` boot task (which stores a user
    password) and any Startup-folder entry, so exactly one gateway starts.

    Difference from a real service, stated plainly: this does NOT appear in
    Services.msc and is managed with schtasks/Get-ScheduledTask rather than
    sc.exe/net start. Reliability of start-at-boot and crash-restart is the same.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File install-gateway-task.ps1 -StartNow
#>
#Requires -RunAsAdministrator
[CmdletBinding()]
param(
    [string]$TaskName = 'Hermes_Gateway',
    [string]$Launcher,
    [string]$HermesHome = "$env:LOCALAPPDATA\hermes",
    [switch]$StartNow,
    [switch]$WhatIfOnly
)

$ErrorActionPreference = 'Stop'

$logDir = Join-Path $HermesHome 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$transcript = Join-Path $logDir 'install-gateway-task.log'
try { Start-Transcript -Path $transcript -Force | Out-Null } catch { }

if (-not $Launcher) { $Launcher = Join-Path $HermesHome 'gateway-service\Hermes_Gateway.cmd' }
if (-not (Test-Path $Launcher)) { throw "launcher not found: $Launcher" }

# The launcher must NOT detach. A detached child makes the task action exit immediately, so the
# task stops supervising the gateway and restart-on-failure never applies — the gateway then runs
# unsupervised until the next boot. Keep it in the foreground so the task owns the process.
$launcherText = Get-Content $Launcher -Raw
if ($launcherText -match 'HERMES_GATEWAY_DETACHED=1') {
    $launcherText = $launcherText -replace 'HERMES_GATEWAY_DETACHED=1', 'HERMES_GATEWAY_DETACHED=0'
    Set-Content -Path $Launcher -Value $launcherText -NoNewline -Encoding ascii
    Write-Host '[ok] launcher set to foreground (HERMES_GATEWAY_DETACHED=0)'
}

Write-Host "Launcher : $Launcher"
Write-Host "Task     : $TaskName (SYSTEM / AtStartup / Highest)"

$action = New-ScheduledTaskAction -Execute $Launcher -WorkingDirectory (Split-Path $Launcher)
$trigger = New-ScheduledTaskTrigger -AtStartup
$principal = New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -RestartCount 999 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -MultipleInstances IgnoreNew
# Task Scheduler requires ISO-8601 durations; TimeSpan.Zero serialises as 00:00:00 and is rejected.
$settings.ExecutionTimeLimit = 'PT0S'
$settings.DisallowStartIfOnBatteries = $false
$settings.StopIfGoingOnBatteries = $false
$settings.Hidden = $true
# A gateway that is "idle" is still doing its job; never let Task Scheduler stop it.
$settings.IdleSettings.StopOnIdleEnd = $false

if ($WhatIfOnly) {
    Write-Host "WHATIF: would register $TaskName and disable legacy tasks"
    exit 0
}

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
    -Principal $principal -Settings $settings -Description 'Hermes Agent Gateway - Messaging Platform Integration (boot-time, SYSTEM)' -Force | Out-Null

Write-Host "[ok] registered $TaskName"

# One gateway only: the legacy boot task stores a user password and would double-start.
foreach ($legacy in @('HermesGateway')) {
    $t = Get-ScheduledTask -TaskName $legacy -ErrorAction SilentlyContinue
    if ($t -and $legacy -ne $TaskName) {
        Stop-ScheduledTask -TaskName $legacy -ErrorAction SilentlyContinue
        Disable-ScheduledTask -TaskName $legacy -ErrorAction SilentlyContinue | Out-Null
        Write-Host "[ok] disabled legacy task $legacy (reversible: Enable-ScheduledTask)"
    }
}

# Startup-folder entry from an older fallback install would also fire at logon.
$startup = [Environment]::GetFolderPath('Startup')
foreach ($name in @('Hermes_Gateway.vbs', 'Hermes_Gateway.lnk', 'Hermes_Gateway.cmd')) {
    $p = Join-Path $startup $name
    if (Test-Path $p) {
        Rename-Item -Path $p -NewName ($name + '.disabled') -Force
        Write-Host "[ok] disabled startup entry $name"
    }
}

if ($StartNow) {
    Start-ScheduledTask -TaskName $TaskName
    Start-Sleep -Seconds 8
}

$info = Get-ScheduledTaskInfo -TaskName $TaskName
$task = Get-ScheduledTask -TaskName $TaskName
Write-Host ""
Write-Host "--- verification ---"
Write-Host ("Task     : {0}  State={1}" -f $TaskName, $task.State)
Write-Host ("Principal: {0} / {1} / {2}" -f $task.Principal.UserId, $task.Principal.LogonType, $task.Principal.RunLevel)
Write-Host ("Trigger  : {0}" -f (($task.Triggers | ForEach-Object { $_.CimClass.CimClassName }) -join ','))
Write-Host ("LastRun  : {0}  Result={1}" -f $info.LastRunTime, $info.LastTaskResult)

$gw = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
      Where-Object { $_.CommandLine -like '*gateway run*' }
if ($gw) {
    foreach ($p in $gw) {
        $owner = (Invoke-CimMethod -InputObject $p -MethodName GetOwner)
        Write-Host ("Gateway  : PID {0} running as {1}\{2}" -f $p.ProcessId, $owner.Domain, $owner.User)
    }
} else {
    Write-Host "Gateway  : no process yet (starts at next boot; use -StartNow to launch it now)"
}
