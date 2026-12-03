param([ValidateSet('cuda', 'cpu')][string]$Device = 'cuda')
. (Join-Path $PSScriptRoot 'runtime.ps1')

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'uv is required. Install uv and add it to PATH, or place its executable on the project drive.'
}
Push-Location $ProjectDir
try {
    uv python install 3.12 --no-bin
    if ($LASTEXITCODE -ne 0) { throw 'Python installation failed.' }
    if (-not (Test-Path -LiteralPath $PythonExe)) {
        uv venv --python 3.12 .venv
        if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
    }
    $TorchIndex = 'https://download.pytorch.org/whl/cu128'
    if ($Device -eq 'cpu') { $TorchIndex = 'https://download.pytorch.org/whl/cpu' }
    uv pip install --python $PythonExe --index-url $TorchIndex 'torch==2.10.0' 'torchvision==0.25.0'
    if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
    uv pip install --python $PythonExe -e '.[model,test]'
    if ($LASTEXITCODE -ne 0) { throw 'Project installation failed.' }
    & $PythonExe -c "import torch, transformers; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"
    if ($LASTEXITCODE -ne 0) { throw 'Import verification failed.' }
} finally { Pop-Location }
