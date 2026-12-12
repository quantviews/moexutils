$ErrorActionPreference = 'Stop'
$name = 'Quantviews Prefect Windows Worker'
$task = Get-ScheduledTask -TaskName $name -TaskPath '\' -ErrorAction Stop
if ($task.Actions.Count -ne 1 -or $task.Actions[0].Arguments -ne '-X utf8 -m moexutils.soyo_worker worker' -or
    $task.Actions[0].Execute -ne 'H:\conda\envs\py312\pythonw.exe' -or
    $task.Actions[0].WorkingDirectory -ne (Split-Path -Parent $PSScriptRoot) -or $task.Triggers.Count) {
    throw 'Unexpected worker definition. No changes made.'
}
$dir = 'F:\moex-data\reports\control-center\windows-worker'
$backup = Join-Path $dir ('before-boot-' + [guid]::NewGuid().ToString('N') + '.xml')
$xml = Export-ScheduledTask -TaskName $name -TaskPath '\'
$xml | Set-Content -LiteralPath $backup -Encoding Unicode
$principal = New-ScheduledTaskPrincipal -UserId $task.Principal.UserId -LogonType S4U -RunLevel Limited
$trigger = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -RestartCount 30 -RestartInterval (New-TimeSpan -Minutes 1)
$changed = $false
try {
    Set-ScheduledTask -TaskName $name -TaskPath '\' -Principal $principal -Trigger $trigger -Settings $settings -ErrorAction Stop | Out-Null
    $changed = $true
    if ((Get-ScheduledTask -TaskName $name).State -eq 'Running') {
        Stop-ScheduledTask -TaskName $name -ErrorAction Stop
        Start-Sleep -Seconds 3
    }
    Start-ScheduledTask -TaskName $name -ErrorAction Stop
    Start-Sleep -Seconds 6
    if ((Get-ScheduledTask -TaskName $name).State -ne 'Running') { throw 'Worker failed to start' }
    Export-ScheduledTask -TaskName $name | Set-Content -LiteralPath (Join-Path $dir 'worker-boot.xml') -Encoding Unicode
} catch {
    if ($changed) {
        Stop-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
        Register-ScheduledTask -TaskName $name -Xml $xml -Force -ErrorAction Stop | Out-Null
        Start-ScheduledTask -TaskName $name -ErrorAction Stop
    }
    throw
}
