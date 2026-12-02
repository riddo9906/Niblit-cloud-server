[CmdletBinding()]
param(
    [string]$VenvPath = 'D:\NiblitAIOS\runtime\cloud\venv'
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$requirements = Join-Path $repo 'requirements.native-windows.lock.txt'
if (-not (Test-Path -LiteralPath $requirements -PathType Leaf)) { throw "Native requirements file missing: $requirements" }
$pythonCommand = Get-Command python -ErrorAction Stop
if (-not (Test-Path -LiteralPath $VenvPath -PathType Container)) {
    [IO.Directory]::CreateDirectory($VenvPath) | Out-Null
    & $pythonCommand.Source -m venv $VenvPath
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create native Cloud virtual environment' }
}
$venvPython = Join-Path $VenvPath 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) { throw "Virtual environment Python missing: $venvPython" }
# Bootstrap the resolver before it reads the hardened lock: pip < 26.2.0 does
# not honour the security floors pinned in requirements.native-windows.txt.
& $venvPython -m pip install --disable-pip-version-check --upgrade 'pip>=26.2.0'
if ($LASTEXITCODE -ne 0) { throw 'Failed to bootstrap pip in the native Cloud virtual environment' }
& $venvPython -m pip install --disable-pip-version-check --requirement $requirements
if ($LASTEXITCODE -ne 0) { throw 'Failed to install pinned native Cloud API dependencies' }
& $venvPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Native Cloud Python environment has dependency conflicts' }
& $venvPython -c "import fastapi, uvicorn, gguf, httpx, jsonschema, opentelemetry.sdk; print('Native Cloud dependencies ready')"
if ($LASTEXITCODE -ne 0) { throw 'Native Cloud dependency import verification failed' }
Write-Output "Native Cloud virtual environment prepared at $VenvPath"
Write-Output "No llama-cpp-python binding or llama.cpp runtime was installed; inference uses the existing operator-managed llama-server."
