param(
    [string]$Python = 'C:\Users\Admin\.conda\envs\GVCC-5090\python.exe',
    [string]$I2VCheckout = 'D:\yzb and lmk\GVCC-rate-I2V-d7711a4',
    [string]$I2VData = 'D:\data\UVG',
    [string]$FLF2VData = 'D:\data\UVG',
    [switch]$PreflightOnly
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$i2v = Join-Path $I2VCheckout 'exp_flf2v\run_i2v_rate_sweep.py'
$beauty = Join-Path $PSScriptRoot 'run_beauty_native_batch.ps1'
$cross = Join-Path $PSScriptRoot 'run_cross_video_transfer.ps1'
foreach ($file in @($Python, $i2v, $beauty, $cross)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing file: $file" }
}
foreach ($dir in @($I2VData, $FLF2VData)) {
    if (-not (Test-Path -LiteralPath $dir -PathType Container)) { throw "Missing directory: $dir" }
}
$head = (& git -C $I2VCheckout rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $head -ne 'd7711a4cc870e75237a403b158d6f8123edc61db') {
    throw "Unexpected I2V checkout version: $head"
}
& $beauty -Python $Python -PreflightOnly
if (-not $?) { throw 'Beauty preflight failed' }
& $cross -Python $Python -DataRoot $FLF2VData -PreflightOnly
if (-not $?) { throw 'Cross-video preflight failed' }
Write-Host 'All preflight checks passed.'
if ($PreflightOnly) { return }

$env:CUDA_VISIBLE_DEVICES = '0,1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
Write-Host '[1/3] Resume I2V rate sweep'
& $Python -u $i2v --lab-root $root --data $I2VData
if ($LASTEXITCODE -ne 0) { throw 'I2V sweep failed; FLF2V phases not started. Rerun to resume.' }
Write-Host '[2/3] Resume Beauty native evaluation'
& $beauty -Python $Python
if (-not $?) { throw 'Beauty native evaluation failed; cross-video phase not started.' }
Write-Host '[3/3] Resume FLF2V cross-video evaluation'
& $cross -Python $Python -DataRoot $FLF2VData
if (-not $?) { throw 'Cross-video evaluation failed; rerun to resume.' }
Write-Host 'All queued phases completed.'
