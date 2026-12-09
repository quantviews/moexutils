param(
  [string]$Python = 'H:\conda\envs\py312\python.exe',
  [string]$Project = 'F:\Yandex.Disk\FINANCE\moexutils'
)
$ErrorActionPreference = 'Stop'
$name = 'Quantviews Financial Analytics delivery'
if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) {
  throw 'Task already exists; inspect it before changing the schedule.'
}
if (!(Test-Path -LiteralPath $Python) -or !(Test-Path -LiteralPath $Project)) {
  throw 'Python or project directory unavailable'
}
$start = (Get-Date).Date.AddHours((Get-Date).Hour).AddMinutes(47)
if ($start -le (Get-Date)) { $start = $start.AddHours(1) }
$trigger = New-ScheduledTaskTrigger -Once -At $start -RepetitionInterval (New-TimeSpan -Hours 1)
$principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType S4U -RunLevel Limited
$action = New-ScheduledTaskAction -Execute $Python -Argument '-m moexutils.control_center_delivery' -WorkingDirectory $Project
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
  -ExecutionTimeLimit (New-TimeSpan -Minutes 15) -RestartCount 2 -RestartInterval (New-TimeSpan -Minutes 5) `
  -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Principal $principal -Settings $settings `
  -Description 'Read-only financial status export and verified delivery to Control Center; no calculations or orders.' -ErrorAction Stop | Out-Null
Get-ScheduledTask -TaskName $name | Select-Object TaskName,State,@{n='LogonType';e={$_.Principal.LogonType}}
Start-ScheduledTask -TaskName $name -ErrorAction Stop
