$ErrorActionPreference = 'Stop'
$name = 'Quantviews Prefect Windows Worker'
$root = 'F:\moex-data\reports\control-center\windows-worker'
$api = 'http://127.0.0.1:14201/api'
function Assert-WorkerIdle {
    $active = Invoke-RestMethod -Uri "$api/flow_runs/filter" -Method Post -ContentType application/json -TimeoutSec 5 -Body '{"flow_runs":{"state":{"type":{"any_":["RUNNING","PENDING"]}}}}'
    if ($active.Count) { throw 'Active run, test cancelled' }
}
function Get-WorkerTunnel {
    $listener = @(Get-NetTCPConnection -LocalPort 14201 -State Listen -ErrorAction SilentlyContinue)
    if ($listener.Count -ne 1) { throw 'Expected one listener' }
    $ssh = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener[0].OwningProcess)"
    $parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($ssh.ParentProcessId)"
    if ($ssh.Name -ne 'ssh.exe' -or $ssh.CommandLine -notlike '*127.0.0.1:14201:127.0.0.1:4200 soyo' -or
        $parent.CommandLine -notlike '*-m moexutils.soyo_worker worker') { throw 'Unknown tunnel' }
    return $ssh
}
$task = Get-ScheduledTask -TaskName $name -TaskPath '\'
if ($task.Principal.LogonType -ne 'S4U' -or $task.Actions[0].Arguments -ne '-X utf8 -m moexutils.soyo_worker worker') {throw 'Unexpected task'}
Assert-WorkerIdle
$old = Get-WorkerTunnel
$children = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($old.ParentProcessId)"
Stop-ScheduledTask -TaskName $name
try {
    Start-Sleep -Seconds 3
    foreach ($child in $children) {
        $remaining = Get-CimInstance Win32_Process -Filter "ProcessId=$($child.ProcessId)"
        if ($remaining -and $remaining.CreationDate -eq $child.CreationDate -and
            ($remaining.ProcessId -eq $old.ProcessId -or $remaining.CommandLine -like '*-m prefect worker start --pool moex-windows *')) {
            Stop-Process -Id $remaining.ProcessId -ErrorAction Stop
        }
    }
} finally {
    Start-ScheduledTask -TaskName $name
}
Start-Sleep -Seconds 20
Assert-WorkerIdle
$before = Get-WorkerTunnel
Stop-Process -Id $before.ProcessId -ErrorAction Stop
$start = Get-Date
do {
    Start-Sleep -Seconds 2
    try {
        $after = Get-WorkerTunnel
        if ($after.ParentProcessId -eq $before.ParentProcessId -and $after.ProcessId -ne $before.ProcessId -and
            (Invoke-RestMethod -Uri "$api/health" -TimeoutSec 3)) {
            [pscustomobject]@{oldSSH=$before.ProcessId;newSSH=$after.ProcessId;supervisor=$after.ParentProcessId;seconds=((Get-Date)-$start).TotalSeconds;checked=(Get-Date).ToString('o')} |
                ConvertTo-Json | Set-Content -LiteralPath "$root\recovery.json" -Encoding UTF8
            exit 0
        }
    } catch { continue }
} while (((Get-Date)-$start).TotalSeconds -lt 100)
throw 'Worker tunnel did not recover'
