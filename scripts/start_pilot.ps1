# 在仓库根目录启动；明确执行脚本后才会进入真实实验。
param([switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$pilotPython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pilotPython)) {
    throw 'Missing .venv. Create the environment and install requirements first.'
}
$env:PYTHONIOENCODING = 'utf-8'
if ($CheckOnly) {
    & $pilotPython -m ldcqa.start_pilot --check-only
} else {
    & $pilotPython -m ldcqa.start_pilot
}
exit $LASTEXITCODE
