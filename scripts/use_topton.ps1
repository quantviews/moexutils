param(
    [switch]$Sync,
    [switch]$Local,
    [string]$Folder = 'F:\moex-topton-reader',
    [string]$Python = 'H:\conda\envs\py312\python.exe'
)
$ErrorActionPreference = 'Stop'
if ($Local) {
    if ($Sync) { throw 'Choose either -Local or -Sync' }
    [Environment]::SetEnvironmentVariable('MOEX_READ_REPLICA', $null, 'Process')
    Write-Output 'MOEX_READ_REPLICA cleared for new processes in this shell.'
    return
}
Push-Location (Split-Path -Parent $PSScriptRoot)
$previous = $env:MOEX_READ_REPLICA
try {
    if ($Sync) {
        & $Python -X utf8 -m moexutils.topton $Folder
        if ($LASTEXITCODE -ne 0) { throw 'TOPTON sync failed' }
    }
    $env:MOEX_READ_REPLICA = (Resolve-Path -LiteralPath $Folder).Path
    & $Python -X utf8 -c "from moexutils import lake; print('TOPTON read-only', lake.REPLICA_INFO['version'], 'checked UTC', lake.REPLICA_INFO['checked_at'], 'bonds through', lake.query('select max(date) from lake.bonds').item())"
    if ($LASTEXITCODE -ne 0) { throw 'TOPTON reader check failed' }
} catch {
    [Environment]::SetEnvironmentVariable('MOEX_READ_REPLICA', $previous, 'Process')
    throw
} finally {
    Pop-Location
}
