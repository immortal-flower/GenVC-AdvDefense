param(
    [string]$Python = 'C:\Users\Admin\.conda\envs\GVCC-5090\python.exe',
    [string]$Data = 'D:\yzb and lmk\dataset-720P\UVG\Beauty_720p.yuv',
    [string]$WanCheckpoint = '',
    [string]$Assets = '',
    [string]$Output = '',
    [string]$ExistingGop2 = 'D:\yzb and lmk\GVCC-yzbcopy\exp_flf2v\results_720p\beauty_gop2_h256_native_20261221_222942_637',
    [switch]$PreflightOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
if (-not $WanCheckpoint) { $WanCheckpoint = Join-Path $PSScriptRoot 'Wan2.1-FLF2V-14B-720P' }
if (-not $Assets) { $Assets = Join-Path $PSScriptRoot 'results_720p\beauty_resolution_shared_formal' }
if (-not $Output) { $Output = Join-Path $PSScriptRoot 'results_720p\beauty_native_resolution_batch' }
$runner = Join-Path $PSScriptRoot 'run_flf2v_experiment.py'

foreach ($file in @($Python, $Data, $runner)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing file: $file" }
}
foreach ($dir in @($WanCheckpoint, $Assets)) {
    if (-not (Test-Path -LiteralPath $dir -PathType Container)) { throw "Missing directory: $dir" }
}

$jobs = @()
foreach ($gop in 0..2) {
    $jobs += [pscustomobject]@{ Name = "gop${gop}_clean"; GOP = $gop; Asset = $null }
    foreach ($size in @('h128_w224', 'h192_w336', 'h256_w448')) {
        foreach ($objective in @('two', 'three')) {
            $name = "gop${gop}_${size}_${objective}"
            $asset = Join-Path $Assets "$name.npz"
            if (-not (Test-Path -LiteralPath $asset -PathType Leaf)) { throw "Missing candidate: $asset" }
            $jobs += [pscustomobject]@{ Name = $name; GOP = $gop; Asset = $asset }
        }
    }
}
Write-Host "Validated $($jobs.Count) jobs; output: $Output"
if ($PreflightOnly) { return }

$env:CUDA_VISIBLE_DEVICES = '0,1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
New-Item -ItemType Directory -Path $Output -Force | Out-Null
$summary = Join-Path $Output 'paired.csv'
$rows = @()

Push-Location $repo
try {
    foreach ($job in $jobs) {
        $metric = Join-Path $Output "$($job.Name)\Beauty\gop$($job.GOP)\metrics.json"
        if ($job.GOP -eq 2 -and $job.Name -match '^gop2_h256_w448_(two|three)$') {
            $oldGroup = $Matches[1]
            $oldMetric = Join-Path $ExistingGop2 "$oldGroup\Beauty\gop2\metrics.json"
            if (Test-Path -LiteralPath $oldMetric -PathType Leaf) { $metric = $oldMetric }
        } elseif ($job.Name -eq 'gop2_clean') {
            $oldMetric = Join-Path $ExistingGop2 'clean\Beauty\gop2\metrics.json'
            if (Test-Path -LiteralPath $oldMetric -PathType Leaf) { $metric = $oldMetric }
        }
        if (Test-Path -LiteralPath $metric -PathType Leaf) {
            Write-Host "SKIP $($job.Name): metrics already exist"
        } else {
            $args = @('-u', $runner, '--data_dir', $Data, '--wan_ckpt', $WanCheckpoint,
                '--output_dir', $Output, '--run_name', $job.Name,
                '--sequences', 'Beauty', '--start_gop', [string]$job.GOP,
                '--num_gops', '1', '--num_frames_per_gop', '33',
                '--height', '720', '--width', '1280', '--seed', '42',
                '--K', '16384', '--M', '64', '--steps', '20', '--ddim_tail', '3',
                '--ref_codec', 'compressai', '--ref_quality', '4', '--defense', 'none')
            if ($null -eq $job.Asset) {
                $args += @('--attack', 'none')
            } else {
                $args += @('--attack', 'vae-pgd', '--attack_file', $job.Asset,
                    '--attack_scope', 'all', '--epsilon', '4')
            }
            Write-Host "RUN $($job.Name) ($($rows.Count + 1)/$($jobs.Count))"
            & $Python @args
            if ($LASTEXITCODE -ne 0) { throw "Failed: $($job.Name), exit $LASTEXITCODE. Rerun to resume." }
            if (-not (Test-Path -LiteralPath $metric -PathType Leaf)) { throw "No metrics after $($job.Name): $metric" }
        }
        $m = Get-Content -LiteralPath $metric -Raw -Encoding UTF8 | ConvertFrom-Json
        foreach ($field in @('PSNR_dB', 'LPIPS', 'BPP')) {
            if ($null -eq $m.$field) { throw "Missing $field in $metric" }
        }
        $rows += [pscustomobject]@{
            Group = $job.Name; GOP = $job.GOP; PSNR_dB = [double]$m.PSNR_dB
            Alex_LPIPS = [double]$m.LPIPS; BPP = [double]$m.BPP
            Metrics = $metric
        }
        $rows | Export-Csv -LiteralPath $summary -NoTypeInformation -Encoding UTF8
    }
} finally { Pop-Location }
Write-Host "Completed $($rows.Count) jobs. Summary: $summary"
