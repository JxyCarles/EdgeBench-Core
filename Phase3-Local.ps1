param(
    [Parameter(Mandatory)][string]$Tokenizer,
    [string]$DependencyDirectory=''
)
$ErrorActionPreference='Stop'
$env:VSLANG='1033'
$env:HF_HUB_OFFLINE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
if ($DependencyDirectory) { $env:PYTHONPATH=$DependencyDirectory }
$env:EB_CPU_MODEL=(Get-ItemPropertyValue 'HKLM:/HARDWARE/DESCRIPTION/System/CentralProcessor/0' -Name ProcessorNameString).Trim()
$vswhere=Join-Path "${env:ProgramFiles(x86)}" 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs=(& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath).Trim()
if (!$vs) { throw 'MSVC x64 build tools were not found.' }
$ctest=Join-Path $vs 'Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/ctest.exe'
$python='C:/Users/IUU/anaconda3/envs/daily/python.exe'
if (!(Test-Path -LiteralPath $python)) { $python=(Get-Command python).Source }
Push-Location -LiteralPath $PSScriptRoot
try {
    ./Build-Local.ps1 -BuildOnly
    & $ctest --test-dir build -C Release --output-on-failure
    if ($LASTEXITCODE) { throw "CTest failed with exit code $LASTEXITCODE" }
    & $python tools/bench_fsm_eval.py --runner build/eb-fsm.exe --weights weights/smollm2-fp32.ebm --tokenizer $Tokenizer --output artifacts/fsm_eval.json
    if ($LASTEXITCODE) { throw "FSM benchmark failed with exit code $LASTEXITCODE" }
    & $python verify.py --phase3
    if ($LASTEXITCODE) { throw "Phase 3 artifact verification failed with exit code $LASTEXITCODE" }
} finally { Pop-Location }
