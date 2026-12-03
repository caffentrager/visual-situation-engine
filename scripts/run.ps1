. (Join-Path $PSScriptRoot 'runtime.ps1')
Push-Location $ProjectDir
try {
    & $PythonExe -m visual_situation @args
    exit $LASTEXITCODE
} finally { Pop-Location }
