param(
  [string]$Python = 'H:/conda/envs/py312/python.exe',
  [string]$Output = 'F:/moex-data/reports/control-center/financial-analytics',
  [ValidateSet('S4U', 'Interactive')][string]$LogonType = 'S4U'
)
$ErrorActionPreference = 'Stop'
$name = 'Quantviews Financial Analytics delivery'
$root = Split-Path -Parent $PSScriptRoot
if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) { throw 'Task already exists; inspect before changing it.' }
$script = Join-Path $PSScriptRoot 'publish_financial_control_center.py'
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$action = New-ScheduledTaskAction -Execute $Python -WorkingDirectory $root -Argument "`"$script`" --output `"$Output`""
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType $LogonType -RunLevel Limited
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddHours(1) -RepetitionInterval (New-TimeSpan -Hours 1)
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 10) -MultipleInstances IgnoreNew -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $name -Action $action -Principal $principal -Trigger $trigger -Settings $settings -ErrorAction Stop | Out-Null
New-Item -ItemType Directory -Force $Output | Out-Null
Export-ScheduledTask -TaskName $name -ErrorAction Stop | Set-Content (Join-Path $Output 'delivery-task.xml') -Encoding utf8
Start-ScheduledTask -TaskName $name -ErrorAction Stop
Write-Output "Registered hourly $LogonType delivery and started verification. Existing calculation schedules unchanged."
