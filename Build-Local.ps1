param([switch]$BuildOnly)
$ErrorActionPreference = 'Stop'
$vswhere = Join-Path "${env:ProgramFiles(x86)}" 'Microsoft Visual Studio/Installer/vswhere.exe'
$env:EB_VS_ROOT = (& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath).Trim()
if (!$env:EB_VS_ROOT) { throw 'MSVC x64 build tools were not found.' }
$cmakeRoot = Join-Path $env:EB_VS_ROOT 'Common7/IDE/CommonExtensions/Microsoft/CMake'
$env:EB_CPU_MODEL = (Get-ItemPropertyValue 'HKLM:/HARDWARE/DESCRIPTION/System/CentralProcessor/0' -Name ProcessorNameString).Trim()
Push-Location -LiteralPath $PSScriptRoot
try {
    & ./tools/build-windows.cmd
    if ($LASTEXITCODE) { throw "Build failed with exit code $LASTEXITCODE." }
    if ($BuildOnly) { return }
    & (Join-Path $cmakeRoot 'CMake/bin/ctest.exe') --test-dir build -C Release --output-on-failure -V
    if ($LASTEXITCODE) { throw "CTest failed with exit code $LASTEXITCODE." }
    & ./build/eb-bench.exe weights artifacts ([DateTimeOffset]::UtcNow.ToString('o')) $env:EB_CPU_MODEL
    if ($LASTEXITCODE) { throw "Benchmark failed with exit code $LASTEXITCODE." }
    & python verify.py
    if ($LASTEXITCODE) { throw "Verification failed with exit code $LASTEXITCODE." }
} finally { Pop-Location }
