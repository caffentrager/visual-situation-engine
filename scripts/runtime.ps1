$ErrorActionPreference = 'Stop'
$ProjectDir = Split-Path -Parent $PSScriptRoot
$RuntimeDir = Join-Path $ProjectDir '.runtime'
$TempDir = Join-Path $RuntimeDir 'tmp'
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
$env:TEMP = $TempDir
$env:TMP = $TempDir
$env:UV_CACHE_DIR = Join-Path $RuntimeDir 'uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $RuntimeDir 'python'
$env:UV_PYTHON_BIN_DIR = Join-Path $RuntimeDir 'bin'
$env:HF_HOME = Join-Path $RuntimeDir 'huggingface'
$env:TORCH_HOME = Join-Path $RuntimeDir 'torch'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:HF_HUB_DISABLE_SYMLINKS = '1'
$env:PYTHONUTF8 = '1'
$PythonExe = Join-Path $ProjectDir '.venv\Scripts\python.exe'
