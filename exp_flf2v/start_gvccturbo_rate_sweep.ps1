[CmdletBinding()]
param(
    [string]$LabRoot = 'D:\yzb and lmk\GVCC-yzbcopy',
    [string]$TurboRoot = 'D:\yzb and lmk\GVCCTurbo_ini',
    [string]$Data = 'D:\data\UVG',
    [string]$Python = 'C:\Users\Admin\.conda\envs\GVCCTurbo\python.exe',
    [string]$Output,
    [switch]$FLF2V
)

$ErrorActionPreference = 'Stop'
if (-not $Output) {
    $Output = Join-Path $TurboRoot 'results\uvg_rate_comparison_v1'
}

$runner = Join-Path $PSScriptRoot 'run_gvccturbo_rate_sweep.py'
$pipeline = Join-Path $TurboRoot 'sde_rf_wan\turbo_pipeline.py'
$requiredFiles = @($Python, $runner, $pipeline)
$requiredDirectories = @($Data)
if ($FLF2V) {
    $requiredFiles += Join-Path $TurboRoot 'experiments\flf2v\run_flf2v_experiment.py'
    $requiredDirectories += Join-Path $LabRoot 'exp_flf2v\Wan2.1-FLF2V-14B-720P'
} else {
    $requiredFiles += Join-Path $LabRoot 'exp_t2v\Wan2.1-T2V-1.3B-Diffusers\model_index.json'
    $requiredDirectories += Join-Path $LabRoot 'exp_i2v\Wan2.1-I2V-14B-720P'
}
foreach ($file in $requiredFiles) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Required file is missing: $file"
    }
}
foreach ($directory in $requiredDirectories) {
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

if ($FLF2V) {
    Write-Host '[1/4] FLF2V 720p smoke'
    & $Python -u $runner @common --output (Join-Path $Output 'smoke') --modes flf2v --m 64 --sequences Beauty --gops 1
    if ($LASTEXITCODE -ne 0) { throw 'FLF2V 720p smoke failed. See the run.log path printed above.' }

    Write-Host '[2/4] FLF2V 720p: four rate points'
    & $Python -u $runner @common --output (Join-Path $Output 'full') --modes flf2v --m 32 64 98 128
    if ($LASTEXITCODE -ne 0) { throw 'FLF2V 720p stopped. See the run.log path printed above.' }

    Write-Host '[3/4] FLF2V 1080p smoke'
    & $Python -u $runner @common --output (Join-Path $Output 'smoke') --modes flf2v --m 80 --sequences Beauty --gops 1
    if ($LASTEXITCODE -ne 0) { throw 'FLF2V 1080p smoke failed. The 720p results are saved. See run.log.' }

    Write-Host '[4/4] FLF2V 1080p: M80'
    & $Python -u $runner @common --output (Join-Path $Output 'full') --modes flf2v --m 80
    if ($LASTEXITCODE -ne 0) { throw 'FLF2V 1080p stopped. See the run.log path printed above.' }

    Write-Host "All five FLF2V rate points completed: $Output"
    return
}

Write-Host '[1/2] Smoke test: one Beauty GOP per mode'
& $Python -u $runner @common --output (Join-Path $Output 'smoke') --modes t2v i2v --m 64 --sequences Beauty --gops 1
if ($LASTEXITCODE -ne 0) { throw 'Smoke test failed. See the run.log path printed above.' }

Write-Host '[2/2] Full experiment: I2V and T2V, four rate points each'
& $Python -u $runner @common --output (Join-Path $Output 'full') --modes t2v i2v --m 32 64 98 128
if ($LASTEXITCODE -ne 0) { throw 'Full experiment stopped. See the run.log path printed above.' }

Write-Host "All eight rate points completed: $Output"
