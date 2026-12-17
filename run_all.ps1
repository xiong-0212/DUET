param(
    [string]$Python = "E:\conda_envs\xxx\python.exe"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python executable not found: $Python"
}

$env:PYTHONIOENCODING = "utf-8"

& $Python (Join-Path $Root "scripts\run_all.py")
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

& $Python -m unittest discover -s (Join-Path $Root "tests") -v
exit $LASTEXITCODE
