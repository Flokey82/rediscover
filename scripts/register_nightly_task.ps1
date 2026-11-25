# Registers a Windows Scheduled Task that runs `rediscover nightly` every night at 02:30.
# Opt-in: run this script yourself (it is NOT executed automatically).
#   powershell -ExecutionPolicy Bypass -File scripts\register_nightly_task.ps1
# Remove later with:  Unregister-ScheduledTask -TaskName "Rediscover Nightly" -Confirm:$false

$repo = Split-Path -Parent $PSScriptRoot
$exe  = Join-Path $repo ".venv\Scripts\rediscover.exe"
$log  = Join-Path $repo "data\nightly_last.log"

$action  = New-ScheduledTaskAction -Execute "powershell.exe" `
           -Argument "-NoProfile -Command `"Set-Location '$repo'; & '$exe' nightly *> '$log'`""
$trigger = New-ScheduledTaskTrigger -Daily -At 2:30am
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -ExecutionTimeLimit (New-TimeSpan -Hours 4)

Register-ScheduledTask -TaskName "Rediscover Nightly" -Action $action -Trigger $trigger -Settings $settings `
  -Description "Rediscover: backup, Lemonade dossiers, research reports, cross-lingual eval" -Force
Write-Host "Registered 'Rediscover Nightly' (daily 02:30). Log: $log"
