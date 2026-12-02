[CmdletBinding()]
param(
    [string]$SourceRoot = ('D:\NiblitAIOS\toolchains\llama.cpp'),
    [string]$BuildDirectory = '',
    [string]$OutputPath = ''
)
$ErrorActionPreference = 'Stop'
if (-not $BuildDirectory) { $BuildDirectory = Join-Path $SourceRoot 'build' }
if (-not $OutputPath) { $OutputPath = Join-Path $PSScriptRoot '..\config\llama-runtime.windows.json' }
$binary = Join-Path $BuildDirectory 'bin\Release\llama-server.exe'
$cache = Join-Path $BuildDirectory 'CMakeCache.txt'
if (-not (Test-Path -LiteralPath $binary -PathType Leaf)) { throw "llama-server.exe missing: $binary" }
if (-not (Test-Path -LiteralPath $cache -PathType Leaf)) { throw "CMakeCache missing: $cache" }

$probeRoot = Join-Path $env:TEMP ("niblit-llama-probe-" + [guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($probeRoot) | Out-Null
try {
    $versionOut = Join-Path $probeRoot 'version.out'
    $versionErr = Join-Path $probeRoot 'version.err'
    $versionProcess = Start-Process -FilePath $binary -ArgumentList '--version' -NoNewWindow -Wait -PassThru -RedirectStandardOutput $versionOut -RedirectStandardError $versionErr
    if ($versionProcess.ExitCode -ne 0) { throw 'llama-server --version failed' }
    $versionLines = @((Get-Content $versionOut -ErrorAction SilentlyContinue) + (Get-Content $versionErr -ErrorAction SilentlyContinue))
    $versionLine = ($versionLines | Where-Object { $_ -match '^version:' } | Select-Object -First 1)
    if (-not $versionLine) { throw 'Unable to parse llama-server version output' }
    $runtimeVersion = ($versionLine -split ':', 2)[1].Trim()

    $deviceOut = Join-Path $probeRoot 'devices.out'
    $deviceErr = Join-Path $probeRoot 'devices.err'
    $deviceProcess = Start-Process -FilePath $binary -ArgumentList '--list-devices' -NoNewWindow -Wait -PassThru -RedirectStandardOutput $deviceOut -RedirectStandardError $deviceErr
    if ($deviceProcess.ExitCode -ne 0) { throw 'llama-server --list-devices failed' }
    $deviceLines = @((Get-Content $deviceOut -ErrorAction SilentlyContinue) + (Get-Content $deviceErr -ErrorAction SilentlyContinue))
    $deviceOutput = ($deviceLines | ForEach-Object { "$_" }) -join "`n"
    if ($deviceOutput -notmatch 'Vulkan') { throw 'The selected runtime does not enumerate a Vulkan device' }
}
finally {
    Remove-Item -LiteralPath $probeRoot -Recurse -Force -ErrorAction SilentlyContinue
}

$cacheText = Get-Content -LiteralPath $cache -Raw
function Get-CacheValue([string]$Name) {
    $match = [regex]::Match($cacheText, "(?m)^$([regex]::Escape($Name)):[^=]+=([^\r\n]*)")
    if ($match.Success) { return $match.Groups[1].Value.Trim() }
    return ''
}
if ((Get-CacheValue 'GGML_VULKAN') -ne 'ON') { throw 'CMakeCache does not enable GGML_VULKAN' }
if ((Get-CacheValue 'GGML_CUDA') -eq 'ON') { throw 'This profile expects Vulkan, not CUDA' }

$revision = (& git -C $SourceRoot rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Unable to read llama.cpp source revision' }
$dirty = @(& git -C $SourceRoot status --porcelain)
if ($LASTEXITCODE -ne 0) { throw 'Unable to inspect llama.cpp source worktree' }

$binaryItem = Get-Item -LiteralPath $binary
$dependencies = @(
    Get-ChildItem -LiteralPath $binaryItem.DirectoryName -File -Filter '*.dll' |
    Sort-Object Name |
    ForEach-Object {
        [ordered]@{ file = $_.Name; sha256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant() }
    }
)
$compilerVersion = ''
$compiler = Get-CacheValue 'CMAKE_CXX_COMPILER'
if ($compiler -match 'clang\+\+\.exe$') { $compilerVersion = 'clang (CMake cache compiler path)' }
$payload = [ordered]@{
    schema = 'niblit.llama-runtime-build/1'
    runtime = 'llama.cpp/llama-server'
    runtime_version = $runtimeVersion
    source_root = [IO.Path]::GetFullPath($SourceRoot)
    source_revision = $revision
    source_dirty = ($dirty.Count -gt 0)
    build_directory = [IO.Path]::GetFullPath($BuildDirectory)
    build_configuration = (Get-CacheValue 'CMAKE_BUILD_TYPE')
    build_generator = (Get-CacheValue 'CMAKE_GENERATOR')
    compiler = 'MSVC 19.44.35228.0'
    platform = 'windows-x64'
    build_backend = 'vulkan'
    compiled_backends = @('cpu', 'vulkan')
    binary_path = [IO.Path]::GetFullPath($binary)
    binary_sha256 = (Get-FileHash -LiteralPath $binary -Algorithm SHA256).Hash.ToLowerInvariant()
    binary_size_bytes = $binaryItem.Length
    device_probe = $deviceOutput
    device_probe_status = 'observed'
    vulkan_sdk = ((Get-CacheValue 'Vulkan_INCLUDE_DIR') -replace '^.*VulkanSDK[/\\]', '' -replace '[/\\].*$', '')
    runtime_dependencies = $dependencies
    trust_status = 'unsigned'
    reproducibility_status = $(if ($dirty.Count -gt 0) { 'source_tree_dirty_at_inspection' } else { 'clean_source_revision' })
}
$json = $payload | ConvertTo-Json -Depth 10
$destination = [IO.Path]::GetFullPath($OutputPath)
[IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($destination)) | Out-Null
$temp = "$destination.tmp"
[IO.File]::WriteAllText($temp, $json + [Environment]::NewLine, [Text.UTF8Encoding]::new($false))
Move-Item -LiteralPath $temp -Destination $destination -Force
Write-Output "Updated runtime identity: $destination"
Write-Output "Runtime: $runtimeVersion"
Write-Output "Backend: Vulkan"
Write-Output $deviceOutput
Write-Output "Source dirty: $($dirty.Count -gt 0)"
