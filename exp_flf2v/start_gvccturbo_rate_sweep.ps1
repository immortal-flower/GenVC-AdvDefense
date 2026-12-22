[CmdletBinding()]
param(
    [string]$LabRoot = 'D:\yzb and lmk\GVCC-yzbcopy',
    [string]$TurboRoot = 'D:\yzb and lmk\GVCCTurbo_ini',
    [string]$Data = 'D:\data\UVG',
    [string]$Python = 'C:\Users\Admin\.conda\envs\GVCCTurbo\python.exe',
    [string]$Output
)

$ErrorActionPreference = 'Stop'
if (-not $Output) {
    $Output = Join-Path $TurboRoot 'results\uvg_rate_comparison_v1'
}

$runner = Join-Path $PSScriptRoot 'run_gvccturbo_rate_sweep.py'
$pipeline = Join-Path $TurboRoot 'sde_rf_wan\turbo_pipeline.py'
$i2v = Join-Path $LabRoot 'exp_i2v\Wan2.1-I2V-14B-720P'
$t2v = Join-Path $LabRoot 'exp_t2v\Wan2.1-T2V-1.3B-Diffusers'
foreach ($file in @($Python, $runner, $pipeline, (Join-Path $t2v 'model_index.json'))) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Required file is missing: $file"
    }
}
foreach ($directory in @($i2v, $Data)) {
    if (-not (Test-Path -LiteralPath $directory -PathType Container)) {
        throw "Required directory is missing: $directory"
    }
}

$env:CUDA_VISIBLE_DEVICES = '0,1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
& $Python -c "import torch; print('Torch', torch.__version__, 'CUDA', torch.version.cuda); assert torch.cuda.device_count() >= 2, 'Two CUDA devices are required for I2V'"
if ($LASTEXITCODE -ne 0) { throw 'CUDA preflight failed in the GVCCTurbo environment.' }

$common = @('--upstream', $TurboRoot, '--lab-root', $LabRoot, '--data', $Data)

Write-Host '[1/2] Smoke test: one Beauty GOP per mode'
& $Python -u $runner @common --output (Join-Path $Output 'smoke') --modes t2v i2v --m 64 --sequences Beauty --gops 1
if ($LASTEXITCODE -ne 0) { throw 'Smoke test failed. See the run.log path printed above.' }

Write-Host '[2/2] Full experiment: I2V and T2V, four rate points each'
& $Python -u $runner @common --output (Join-Path $Output 'full') --modes t2v i2v --m 32 64 98 128
if ($LASTEXITCODE -ne 0) { throw 'Full experiment stopped. See the run.log path printed above.' }

Write-Host "All eight rate points completed: $Output"
