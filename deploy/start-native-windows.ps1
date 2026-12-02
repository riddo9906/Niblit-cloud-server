[CmdletBinding()]
param(
    [int]$Port = 8791,
    [string]$ModelDirectory = 'D:\models',
    [string]$ManifestDirectory = 'D:\NiblitAIOS\runtime\cloud\manifests',
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$sourceRoot = 'D:\NiblitAIOS\toolchains\llama.cpp'
$binary = Join-Path $sourceRoot 'build\bin\Release\llama-server.exe'
$runtimeManifest = Join-Path $repo 'config\llama-runtime.windows.json'
$venvPython = 'D:\NiblitAIOS\runtime\cloud\venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    throw "Native Cloud virtual environment missing. Run deploy\prepare-native-windows.ps1 first."
}
if (-not (Test-Path -LiteralPath $binary -PathType Leaf)) { throw "Expected existing llama.cpp server binary missing: $binary" }
if (-not (Test-Path -LiteralPath $ModelDirectory -PathType Container)) { throw "GGUF model directory missing: $ModelDirectory" }
if (Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue) {
    throw "Cloud port $Port is already occupied; this launcher will not stop or replace an existing process."
}
& $venvPython -c "import fastapi, uvicorn, gguf, httpx, jsonschema, opentelemetry.sdk"
if ($LASTEXITCODE -ne 0) { throw 'The prepared native Cloud environment is missing pinned API dependencies' }
# Re-probe the exact executable and DLL set on every Cloud start so a
# changed binary cannot be mistaken for the previously approved build.
& (Join-Path $PSScriptRoot 'refresh-native-llama-manifest.ps1')
[IO.Directory]::CreateDirectory($ManifestDirectory) | Out-Null
$env:NIBLIT_DEPLOYMENT_PROFILE = 'native-windows-vulkan'
$env:NIBLIT_CLOUD_INFERENCE_BACKEND = 'llama_server'
$env:NIBLIT_LLAMA_SERVER_BIN = $binary
$env:NIBLIT_LLAMA_RUNTIME_MANIFEST = $runtimeManifest
$env:NIBLIT_GGUF_MODEL_DIR = $ModelDirectory
$env:NIBLIT_MODEL_MANIFEST_DIR = $ManifestDirectory
$env:NIBLIT_MODEL_MANIFEST_REQUIRED = '1'
$env:NIBLIT_LLAMA_SERVER_NGL = '-1'
$env:NIBLIT_LLAMA_SERVER_READY_TIMEOUT = '300'
$env:NIBLIT_LLAMA_SERVER_TIMEOUT = '180'
$env:NIBLIT_CLOUD_BIND_HOST = '127.0.0.1'
$env:NIBLIT_PORT = "$Port"
Set-Location $repo
if ($DryRun) {
    Write-Output "Native Cloud deployment preflight passed."
    Write-Output "Cloud port: $Port (currently free)"
    Write-Output "Inference binary: $binary"
    Write-Output "Runtime profile: $env:NIBLIT_DEPLOYMENT_PROFILE"
    Write-Output "Model directory: $env:NIBLIT_GGUF_MODEL_DIR"
    Write-Output "Manifest directory: $env:NIBLIT_MODEL_MANIFEST_DIR"
    Write-Output "Python environment: $venvPython"
    return
}
& $venvPython -m uvicorn app.main:app --host 127.0.0.1 --port $Port
