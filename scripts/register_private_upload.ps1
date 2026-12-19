[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Portfolio,
    [Parameter(Mandatory)][string]$Research,
    [Parameter(Mandatory)][string]$Python
)
$ErrorActionPreference = 'Stop'
$name = 'Quantviews private inputs to TOPTON'
$python = (Get-Item -LiteralPath $Python -ErrorAction Stop).FullName
$portfolio = (Get-Item -LiteralPath $Portfolio -ErrorAction Stop).FullName
$research = (Get-Item -LiteralPath $Research -ErrorAction Stop).FullName
$root = Split-Path -Parent $PSScriptRoot
if ((Get-TimeZone).Id -ne 'Russian Standard Time') { throw 'Expected Moscow time' }
if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) { throw 'Refusing to replace existing task' }
$user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$daily = New-ScheduledTaskTrigger -Daily -At '22:30'
$login = New-ScheduledTaskTrigger -AtLogOn -User $user
$login.Delay = 'PT20M'
$action = New-ScheduledTaskAction -Execute $python -WorkingDirectory $root -Argument ('-X utf8 deploy/topton/private_inputs.py --portfolio "{0}" --research "{1}"' -f $portfolio, $research)
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 10) -RestartCount 2 -RestartInterval (New-TimeSpan -Minutes 15)
Register-ScheduledTask -TaskName $name -Action $action -Trigger @($daily,$login) -Settings $settings -Principal $principal -ErrorAction Stop
