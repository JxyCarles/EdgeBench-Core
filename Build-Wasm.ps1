param([Parameter(Mandatory)][string]$Sdk)
$ErrorActionPreference='Stop'
$Sdk=(Resolve-Path -LiteralPath $Sdk).Path
$envScript=Join-Path $Sdk 'emsdk_env.ps1'
. $envScript
$vswhere=Join-Path "${env:ProgramFiles(x86)}" 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs=(& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath).Trim()
$cmakeBase=Join-Path $vs 'Common7/IDE/CommonExtensions/Microsoft/CMake'
$cmake=Join-Path $cmakeBase 'CMake/bin/cmake.exe'
$ninja=Join-Path $cmakeBase 'Ninja/ninja.exe'
Push-Location -LiteralPath $PSScriptRoot
try {
    & "$Sdk/upstream/emscripten/emcmake.bat" $cmake -S wasm -B build/wasm -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja" -DCMAKE_BUILD_TYPE=Release
    if ($LASTEXITCODE) { throw "WASM configure failed: $LASTEXITCODE" }
    & $cmake --build build/wasm
    if ($LASTEXITCODE) { throw "WASM build failed: $LASTEXITCODE" }
    $emversion=(& "$Sdk/upstream/emscripten/emcc.bat" --version | Select-Object -First 1)
    $cpu=(Get-ItemPropertyValue 'HKLM:/HARDWARE/DESCRIPTION/System/CentralProcessor/0' -Name ProcessorNameString).Trim()
    & 'C:/Users/IUU/anaconda3/envs/daily/python.exe' tools/export_web_asset.py --output frontend/public/wasm --compiler "$emversion" --cpu $cpu
    if ($LASTEXITCODE) { throw "Model layer export failed: $LASTEXITCODE" }
} finally { Pop-Location }
