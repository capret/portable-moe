param(
    [string]$ServerExe,
    [string]$FirstShard,
    [ValidateRange(1,65535)][int]$Port = 8743
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
if (-not $ServerExe) { $ServerExe = Join-Path $project 'artifacts/llama-b13171/llama-server.exe' }
if (-not $FirstShard) { $FirstShard = Join-Path $project 'artifacts/qwen4-q2k/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf' }
if (-not (Test-Path -LiteralPath $ServerExe -PathType Leaf)) { throw "Missing llama-server executable: $ServerExe" }
if (-not (Test-Path -LiteralPath $FirstShard -PathType Leaf)) { throw "Missing first Qwen shard: $FirstShard" }
$log = Join-Path $project 'artifacts/llama-server.log'
& $ServerExe --model $FirstShard --alias Qwen4-35B-A3B --device Vulkan0 --fit on --fit-target 1024 --ctx-size 4096 --parallel 1 --reasoning off --metrics --slots --host 127.0.0.1 --port $Port --log-file $log --log-colors off
exit $LASTEXITCODE
