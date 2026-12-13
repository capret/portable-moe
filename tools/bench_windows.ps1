# Run one local Windows Qwen4 benchmark configuration. Each run owns its
# temporary server and writes to a fresh folder under artifacts/results.
param(
    [Parameter(Mandatory)][ValidateSet('llama','strata','profiled','overlap','resident','resident-serial','tiered')][string]$Mode,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run,
    [ValidateRange(1,65535)][int]$Port = 8765,
    [ValidateRange(1,100)][int]$Rounds = 5,
    [ValidatePattern('^(adaptive|auto|[0-9]{2,3})$')][string]$Slots = '143',
    [ValidateRange(0,4294967295)][long]$ExpertHostMiB,
    [ValidateRange(0,32)][int]$Adapter = 0,
    [switch]$DraftFirst
)
$ErrorActionPreference='Stop'
$root = Split-Path -Parent $PSScriptRoot
$dir = Join-Path $root "artifacts/results/$Run/$Mode"
if (Test-Path -LiteralPath $dir) {throw "Choose a fresh run name. Already exists $dir"}
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {throw 'Test port in use'}
if (Get-Process -Name 'llama-server','strata','portable_moe-*' -ErrorAction SilentlyContinue) {throw 'An inference process is already running'}
$free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB
"Free memory before $Mode loading $free GiB"
$base="http://127.0.0.1:$Port"
$bench = Join-Path $PSScriptRoot 'bench_reference.py'
$build = 'b13171'
$desktop = "$root\artifacts\strata"
$native = $Mode -notin 'llama','strata'
$python=(Get-Command python.exe).Source
$oldPath=$env:PATH
$oldEngine=$env:STRATA_ENGINE
$oldCache=$env:STRATA_NO_AUTO_CONVERSATION_CACHE
$null=New-Item -ItemType Directory -Path $dir
$server=$null
try {
    if ($native) {
        $exe="$root\target\release\portable-moe.exe"
        $build=(Get-FileHash -LiteralPath $exe).Hash
        $layout = if ($Mode -eq 'tiered') {'tiered'} elseif ($Mode -like 'resident*') {'resident'} else {'profiled'}
        $settings="--adapter $Adapter console --native --context 2048 --max-running 1 --kv-cache f16 --slots $Slots --cache-layout $layout --cache-policy adaptive --gpu-route-layers 40 --prefill-kernel f16 --expert-kernel matrix --short-windows --dflash --draft-vocab full --verify-window adaptive --port $Port"
        if ($PSBoundParameters.ContainsKey('ExpertHostMiB')) { $settings+=" --expert-host-mib $ExpertHostMiB" }
        if ($Mode -in 'overlap','resident','tiered') { $settings+=' --overlap-transfers' }
    } elseif ($Mode -eq 'llama') {
        $exe="$root\artifacts\llama-b13171\llama-server.exe"
        $shard="$root\artifacts\qwen4-q2k\Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf"
        $settings='--model "'+$shard+'" --alias Qwen4-35B-A3B --device Vulkan'+$Adapter+" --fit on --fit-target 1024 --ctx-size 2048 --parallel 1 --reasoning off --metrics --slots --host 127.0.0.1 --port $Port --log-colors off"
    } else {
        $exe="$desktop\python\python.exe"
        $config=Get-Content -Raw -LiteralPath "$desktop\q2k\server.json" | ConvertFrom-Json
        $config.log="$dir\engine.log"
        $config.port=$Port
        $configPath="$dir\server.json"
        [IO.File]::WriteAllText($configPath, ($config|ConvertTo-Json -Depth 8))
        $env:STRATA_ENGINE="$desktop\hip\strata.exe"
        $env:STRATA_NO_AUTO_CONVERSATION_CACHE='1'
        $env:PATH="$desktop\hip;$env:PATH"
        $settings='"'+$desktop+'\serve\server.py" --engine strata --config "'+$configPath+'" --host 127.0.0.1 --port '+$Port+' --offline --parallel 1 --no-api-key'
    }
    [IO.File]::WriteAllText("$dir\launch.txt",$settings)
    $server=Start-Process -FilePath $exe -ArgumentList $settings -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput "$dir\server.log" -RedirectStandardError "$dir\server.err" -PassThru
    $deadline=(Get-Date).AddMinutes(6)
    do {
        Start-Sleep -Milliseconds 1000
        if ($server.HasExited -or (Get-Date) -gt $deadline) {
            Get-Content -LiteralPath "$dir\server.log","$dir\server.err" -Tail 8
            throw "Failed to start $Mode"
        }
        $state=$null
        $url=if ($native) {"$base/api/state"} else {"$base/v1/models"}
        try { $state=Invoke-RestMethod -Uri $url -TimeoutSec 8 } catch { continue }
        if ($native -and $state.engine.error) {throw $state.engine.error}
    } until (($native -and $state.engine.running) -or (!$native -and $state.data.Count -gt 0))
    $common=@('--port',"$Port",'--rounds',"$Rounds")
    if ($native) {
        $state.native.cache_plan | Select-Object adaptive,total_slots,pool_bytes,host_bank_bytes,resident_layers,stream_cache_bytes,gpu_route_layers,reserve_mib,headroom_bytes | Format-List
        $drafts=if ($DraftFirst){'7','off'}else{'off','7'}
        foreach ($draft in $drafts) {
            & $python $bench @common --engine native --build $build --draft $draft --output "$dir\$draft.jsonl"
            if ($LASTEXITCODE -ne 0) {throw "Failed $Mode benchmark with draft $draft"}
            $runtime=(Invoke-RestMethod -Uri "$base/api/state" -TimeoutSec 8).native.cache_runtime
            if ($runtime) { [IO.File]::WriteAllText("$dir/runtime-$draft.json", ($runtime|ConvertTo-Json)) }
        }
    } elseif ($Mode -eq 'llama') {
        & $python $bench @common --engine llama.cpp --build $build --backend Vulkan --pack Q2_K --context 2048 --output "$dir\off.jsonl"
        if ($LASTEXITCODE -ne 0) {throw 'Failed llama.cpp benchmark'}
    } else {
        & $python $bench @common --engine strata --build 0.1.76 --backend HIP --pack Q2_K --context 2048 --draft off --output "$dir\off.jsonl"
        if ($LASTEXITCODE -ne 0) {throw 'Failed Strata benchmark'}
    }
} finally {
    $env:PATH=$oldPath
    $env:STRATA_ENGINE=$oldEngine
    $env:STRATA_NO_AUTO_CONVERSATION_CACHE=$oldCache
    if ($server -and !$server.HasExited) {
        if ($native) {
            try {
                $null=Invoke-RestMethod -Uri "$base/api/model" -Method Post -ContentType 'application/json' -Body '{"load":false}' -TimeoutSec 10
                Start-Sleep -Seconds 2
            } catch { Write-Warning 'Could not unload through the API' }
        }
        if (!$server.HasExited) { Stop-Process -InputObject $server }
        $null=$server.WaitForExit(10000)
    }
}
