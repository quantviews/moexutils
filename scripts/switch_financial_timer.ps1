param([switch]$Rollback)
$ErrorActionPreference = 'Stop'
$name = 'Quantviews Financial Analytics delivery'
$task = Get-ScheduledTask -TaskName $name -TaskPath '\' -ErrorAction Stop
if ($task.Actions.Count -ne 1 -or $task.Actions[0].Arguments -notlike '*\scripts\publish_financial_control_center.py" --output "F:/moex-data/reports/control-center/financial-analytics"' -or
    $task.Triggers.Count -ne 1 -or $task.Triggers[0].Repetition.Interval -ne 'PT1H') { throw 'Unexpected task definition' }
if ($Rollback) {
    Enable-ScheduledTask -InputObject $task -ErrorAction Stop | Out-Null
} else {
    if ($task.State -ne 'Ready') {throw 'Expected idle Windows delivery'}
    $path = 'F:\moex-data\reports\control-center\financial-analytics\before-prefect-' + [guid]::NewGuid().ToString('N') + '.xml'
    Export-ScheduledTask -TaskName $name -TaskPath '\' | Set-Content -LiteralPath $path -Encoding Unicode
    Disable-ScheduledTask -InputObject $task -ErrorAction Stop | Out-Null
}
