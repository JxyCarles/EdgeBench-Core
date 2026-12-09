param(
    [Parameter(Mandatory)][ValidateSet('api','web')][string]$Service,
    [string]$Python='E:/Storage/CodeStorage/IUU26/qiuzhiPrj/EdgeBenchStudio/.venv/Scripts/python.exe',
    [int]$ApiPort=8877,
    [int]$WebPort=3777
)
$ErrorActionPreference='Stop'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:NEXT_TELEMETRY_DISABLED='1'
$env:EDGEBENCH_API_ORIGIN="http://127.0.0.1:$ApiPort"
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Service -eq 'api') {
        & $Python -m uvicorn backend.app:app --host 127.0.0.1 --port $ApiPort
    } else {
        Push-Location -LiteralPath frontend
        try { & npm.cmd run start -- --hostname 127.0.0.1 --port $WebPort }
        finally { Pop-Location }
    }
    exit $LASTEXITCODE
} finally { Pop-Location }
