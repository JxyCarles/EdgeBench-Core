$ErrorActionPreference='Stop'
$env:VSLANG='1033'
$vswhere=Join-Path "${env:ProgramFiles(x86)}" 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs=(& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath).Trim()
if (!$vs) { throw 'MSVC x64 build tools were not found.' }
$ctest=Join-Path $vs 'Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/ctest.exe'
$env:EB_CPU_MODEL=(Get-ItemPropertyValue 'HKLM:/HARDWARE/DESCRIPTION/System/CentralProcessor/0' -Name ProcessorNameString).Trim()
$python='C:/Users/IUU/anaconda3/envs/daily/python.exe'
if (!(Test-Path -LiteralPath $python)) { $python=(Get-Command python).Source }
Push-Location -LiteralPath $PSScriptRoot
try {
    ./Build-Local.ps1 -BuildOnly
    & $ctest --test-dir build -C Release --output-on-failure -V
    if ($LASTEXITCODE) { throw "CTest failed with exit code $LASTEXITCODE" }
    & ./build/test-kv-cache.exe weights/smollm2-fp32.ebm artifacts/kv_bench.json ([DateTimeOffset]::UtcNow.ToString('o')) $env:EB_CPU_MODEL
    if ($LASTEXITCODE) { throw "KV benchmark failed with exit code $LASTEXITCODE" }
    & $python tools/check_forward.py --reference artifacts/hf_reference.json --runner build/eb-run.exe --weights weights/smollm2-fp32.ebm --output artifacts/forward_validation.json --with-quantized-kv
    if ($LASTEXITCODE) { throw "Forward validation failed with exit code $LASTEXITCODE" }
    & $python verify.py --phase2
    if ($LASTEXITCODE) { throw "Artifact verification failed with exit code $LASTEXITCODE" }
} finally { Pop-Location }
