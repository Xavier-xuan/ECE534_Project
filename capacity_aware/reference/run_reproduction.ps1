param([switch]$Offline)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Run setup.ps1 first.' }
& $pythonPath -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Core validation failed.' }
$benchmarkArgs = @('-m', 'capacity_qwen.layer_bench')
if ($Offline) { $benchmarkArgs += '--local-files-only' }
& $pythonPath @benchmarkArgs
if ($LASTEXITCODE -ne 0) { throw 'Pretrained layer benchmark failed.' }
& $pythonPath -m capacity_qwen.report results\layer_benchmark.json
if ($LASTEXITCODE -ne 0) { throw 'Report generation failed.' }
