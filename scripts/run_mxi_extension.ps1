param([string]$ProbeDirectory)
$ErrorActionPreference = 'Stop'
$env:MOEX_DATA_ROOT = 'F:\moex-data'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
if ($ProbeDirectory) {
    & 'H:\conda\envs\py312\python.exe' -m moexutils.mxi_extension --probe-dir $ProbeDirectory
} else {
    & 'H:\conda\envs\py312\python.exe' -m moexutils.mxi_extension
}
exit $LASTEXITCODE
