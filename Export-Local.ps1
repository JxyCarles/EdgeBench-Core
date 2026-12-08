param(
    [string]$Python = 'C:/Users/IUU/anaconda3/envs/daily/python.exe',
    [string]$DependencyDirectory = (Join-Path $PSScriptRoot '.deps'),
    [string]$TorchSitePackages = '',
    [string]$ModelCache = (Join-Path $PSScriptRoot '.hf-cache'),
    [switch]$LocalOnly
)
$ErrorActionPreference = 'Stop'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HOME = $ModelCache
$env:HF_HUB_DISABLE_XET = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:PYTHONPATH = ((@($DependencyDirectory,$TorchSitePackages) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }) -join [IO.Path]::PathSeparator)
$env:EB_CPU_MODEL = (Get-ItemPropertyValue 'HKLM:/HARDWARE/DESCRIPTION/System/CentralProcessor/0' -Name ProcessorNameString).Trim()
Push-Location -LiteralPath $PSScriptRoot
try {
    $argsForPython = @('tools/export_weights.py')
    if ($LocalOnly) { $argsForPython += '--local-only' }
    & $Python @argsForPython
    if ($LASTEXITCODE) { throw "Weight export failed with exit code $LASTEXITCODE." }
} finally { Pop-Location }
