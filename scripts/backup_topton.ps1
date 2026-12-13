# One invocation from the owner's Windows session. Never export credentials to SSH.
param([switch]$VerifyOnly, [switch]$ReadAll, [switch]$ListSnapshots,
      [ValidatePattern('^[0-9a-f]{8,64}$')][string]$RestoreId, [string]$Target,
      [switch]$CatalogOnly)
$ErrorActionPreference = 'Stop'
$root = '\\192.168.1.40\data\backup\moex-data\topton-v1'
$dir = Join-Path $env:LOCALAPPDATA 'Quantviews\MoexBackup'
$restic = Join-Path $dir 'restic_0.20.0_windows_amd64.exe'
$secure = Get-Content -LiteralPath (Join-Path $dir 'topton-recovery.dpapi') | ConvertTo-SecureString
$project = Split-Path -Parent $PSScriptRoot
function Invoke-ToptonRestic {
    [Net.NetworkCredential]::new('', $secure).Password | & $restic -r $root @args
    if ($LASTEXITCODE) {throw 'Restic verification failed'}
}
if ($ListSnapshots) {
    Invoke-ToptonRestic snapshots
    return
}
if ($RestoreId -or $Target -or $CatalogOnly) {
    if (!$RestoreId -or !$Target -or (Test-Path -LiteralPath $Target)) {
        throw 'Specify a snapshot ID and a new target directory'
    }
    $filters = @()
    if ($CatalogOnly) {
        $filters = @('--include','/data/moex/ops/stage/catalog.dump','--include','/data/moex/ops/stage/expected.json')
    }
    Invoke-ToptonRestic restore $RestoreId --target $Target --verify @filters
    return
}
if (!$VerifyOnly) {
    # A validated direct timer owns publication. Keep the existing Windows
    # trigger as an independent repository check with its recovery key.
    $owner = ssh -T -o BatchMode=yes -o ConnectTimeout=15 topton 'if systemctl --user is-active --quiet moex-market-backup.timer; then echo direct; else echo relay; fi'
    if ($LASTEXITCODE -or $owner -notin @('direct','relay')) {throw 'Cannot determine backup owner'}
    if ($owner -eq 'direct') { $VerifyOnly = $true }
}
if (!$VerifyOnly) {
    ssh -T -o BatchMode=yes -o ConnectTimeout=15 topton 'bash /data/moex/ops/market-backup.sh refresh'
    if ($LASTEXITCODE) {throw 'TOPTON snapshot preparation failed'}
    & 'H:\conda\envs\py312\python.exe' -X utf8 -u "$project\deploy\topton\nas_relay.py" $root
    if ($LASTEXITCODE) {throw 'NAS transfer failed'}
}
$receipt = ssh -T -o BatchMode=yes topton 'cat /data/moex/ops/prepared.json' | ConvertFrom-Json
if ($LASTEXITCODE -or $receipt.snapshot -cnotmatch '^[a-f0-9]{64}$') {throw 'Invalid receipt'}
$verified = Invoke-ToptonRestic snapshots --json $receipt.snapshot | ConvertFrom-Json
if (@($verified).Count -ne 1 -or $verified[0].id -cne $receipt.snapshot) {throw 'Snapshot missing on NAS'}
if ($ReadAll) {
    Invoke-ToptonRestic check --read-data
} else {
    Invoke-ToptonRestic check
}
$report = [ordered]@{
    verified_at = (Get-Date -Format o)
    prepared_at = $receipt.prepared_at
    snapshot = $receipt.snapshot
    version = $receipt.version
    files = $receipt.files
    bytes = $receipt.bytes
    read_all = [bool]$ReadAll
}
$tmp = Join-Path $dir ('topton-' + [guid]::NewGuid().ToString('N') + '.tmp')
$report | ConvertTo-Json | Set-Content -LiteralPath $tmp -Encoding utf8
Move-Item -LiteralPath $tmp -Destination (Join-Path $dir 'topton-latest.json') -Force
$report
