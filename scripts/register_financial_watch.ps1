$ErrorActionPreference = 'Stop'
$name = 'Quantviews MOEX health watch'
$python = 'H:\conda\envs\py312\python.exe'
$project = Split-Path -Parent $PSScriptRoot
if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) { throw 'Watch already registered' }
if (!(Test-Path -LiteralPath $python) -or !(Test-Path -LiteralPath "$project\moexutils\financial_watch.py")) {
    throw 'Missing runtime'
}
$action = New-ScheduledTaskAction -Execute $python -Argument '-X utf8 -m moexutils.financial_watch --notify' -WorkingDirectory $project
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(10) -RepetitionInterval (New-TimeSpan -Minutes 10)
$principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType S4U -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 2) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Description 'MOEX health only. Notify owner on new incidents.' | Out-Null
Start-ScheduledTask -TaskName $name
