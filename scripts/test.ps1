param([switch]$Model, [switch]$Desktop)
. (Join-Path $PSScriptRoot 'runtime.ps1')
$env:PYTEST_DEBUG_TEMPROOT = $TempDir
$env:HF_HUB_OFFLINE = '1'
$env:HF_HUB_DISABLE_PROGRESS_BARS = '1'
if ($Model) { $env:VISION_TEST_MODEL = '1' }
if ($Desktop) { $env:VISION_TEST_DESKTOP = '1' }
Push-Location $ProjectDir
try {
    & $PythonExe -m pytest -q
    exit $LASTEXITCODE
} finally { Pop-Location }
