# Registers a weekly Windows Scheduled Task to automatically sync new StatCan & OMAFA releases.
# Statistics Canada publishes agricultural releases at 8:30 AM ET; this runs Mondays at 9:00 AM local time.
param(
    [switch]$AutoApply,
    [switch]$Unregister
)
$ErrorActionPreference = "Stop"
$TaskName = "OFA-CanadianFarmIncome-DataMonitor"
$Root = Split-Path -Parent $PSScriptRoot
$Script = "$Root\scripts\sync_data.ps1"

if ($Unregister) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "Removed scheduled task '$TaskName'." -ForegroundColor Yellow
    exit 0
}

$arg = if ($AutoApply) { "-NoProfile -ExecutionPolicy Bypass -File `"$Script`" -Update" } `
       else            { "-NoProfile -ExecutionPolicy Bypass -File `"$Script`"" }

$action = New-ScheduledTaskAction -Execute "pwsh.exe" -Argument $arg -WorkingDirectory $Root
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday -At 9:00AM
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
Write-Host "Registered scheduled task '$TaskName' (Mondays at 9:00 AM, AutoApply=$AutoApply)." -ForegroundColor Green
