[CmdletBinding()]
param()
$Python = 'H:\conda\envs\py312\python.exe'
$ErrorActionPreference = 'Stop'
$name = 'Quantviews TOPTON NAS backup'
$project = Split-Path -Parent $PSScriptRoot
$homeDir = Join-Path $env:LOCALAPPDATA 'Quantviews\MoexBackup'
if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) {
    throw 'Task exists. Refusing to modify any registered schedule.'
}
foreach ($file in @($Python, "$homeDir\topton-recovery.dpapi", "$homeDir\restic_0.20.0_windows_amd64.exe", "$project\deploy\topton\nas_relay.py")) {
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing $file" }
}
if ((Get-TimeZone).Id -ne 'Russian Standard Time') { throw 'Expected Moscow local time' }
$user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$weekly = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Tuesday,Wednesday,Thursday,Friday,Saturday -At '04:45'
$login = New-ScheduledTaskTrigger -AtLogOn -User $user
$login.Delay = 'PT15M'
$action = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -Argument '-NoProfile -NonInteractive -WindowStyle Hidden -File ".\scripts\backup_topton.ps1"' -WorkingDirectory $project
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -RunOnlyIfNetworkAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 4) -RestartCount 4 -RestartInterval (New-TimeSpan -Minutes 20) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $name -Action $action -Trigger @($weekly,$login) -Principal $principal -Settings $settings -Description 'Encrypted TOPTON MOEX backup via Windows to NAS. Catch up at sign-in.' | Out-Null
Get-ScheduledTaskInfo -TaskName $name | Select-Object NextRunTime
