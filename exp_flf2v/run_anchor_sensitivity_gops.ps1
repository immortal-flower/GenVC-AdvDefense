[CmdletBinding()]
param(
    [string]$Python = 'C:\Users\Admin\.conda\envs\GVCC-5090\python.exe',
    [string]$Data = 'D:\yzb and lmk\dataset-720P\UVG',
    [string]$Weights,
    [string]$Sequence = 'Jockey',
    [ValidateRange(1, 100)]
    [int]$NumGops = 3
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$runner = Join-Path $PSScriptRoot 'run_flf2v_experiment.py'
if (-not $Weights) { $Weights = Join-Path $PSScriptRoot 'Wan2.1-FLF2V-14B-720P' }
foreach ($p in @($Python, $Data, $Weights, $runner)) {
    if (-not (Test-Path -LiteralPath $p)) { throw "Missing required path: $p" }
}
$Python = (Resolve-Path -LiteralPath $Python).Path
$Data = (Resolve-Path -LiteralPath $Data).Path
$Weights = (Resolve-Path -LiteralPath $Weights).Path
foreach ($flag in @('--grayscale_anchor_control', '--reuse_codebook', '--start_gop')) {
    if (-not (Select-String -LiteralPath $runner -SimpleMatch $flag -Quiet)) {
        throw "Update the FLF2V runner first; missing option $flag."
    }
}
$out = Join-Path $PSScriptRoot ('results_720p\anchor_sensitivity_' +
    (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))

function Invoke-FLF2V {
    param([string[]]$Options)
    & $Python -u $runner @Options
    if ($LASTEXITCODE -ne 0) { throw "FLF2V exited with code $LASTEXITCODE. Partial results: $out" }
}

function Read-GopMetrics {
    param([string]$Group, [int]$Gop)
    $path = Join-Path $out "$Group\$Sequence\gop$Gop\metrics.json"
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing metrics: $path" }
    $metrics = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
    foreach ($key in @('PSNR_dB', 'LPIPS', 'BPP')) {
        if ($null -eq $metrics.$key) { throw "Missing ${key}: $path" }
    }
    return $metrics
}

$common = @(
    '--data_dir', $Data, '--wan_ckpt', $Weights, '--output_dir', $out,
    '--sequences', $Sequence, '--num_frames_per_gop', '33', '--seed', '42',
    '--K', '16384', '--M', '64', '--steps', '20', '--ddim_tail', '3',
    '--attack', 'none', '--defense', 'none', '--ref_codec', 'gt'
)
Push-Location -LiteralPath $repo
try {
    Invoke-FLF2V -Options ($common + @('--run_name', 'clean', '--start_gop', '0', '--num_gops', "$NumGops"))
    $rows = foreach ($g in 0..($NumGops - 1)) {
        $clean = Read-GopMetrics -Group 'clean' -Gop $g
        $book = Join-Path $out "clean\$Sequence\gop$g\codebook.tdcm"
        if (-not (Test-Path -LiteralPath $book -PathType Leaf)) { throw "Missing clean codebook: $book" }
        $grayRun = "gray_gop$g"
        Invoke-FLF2V -Options ($common + @(
            '--run_name', $grayRun, '--start_gop', "$g", '--num_gops', '1',
            '--reuse_codebook', $book, '--grayscale_anchor_control'
        )) | Out-Host
        $gray = Read-GopMetrics -Group $grayRun -Gop $g
        [pscustomobject]@{
            Sequence = $Sequence
            GOP = $g
            Clean_PSNR_dB = $clean.PSNR_dB
            Gray_PSNR_dB = $gray.PSNR_dB
            Clean_LPIPS = $clean.LPIPS
            Gray_LPIPS = $gray.LPIPS
            Clean_BPP = $clean.BPP
            Gray_BPP = $gray.BPP
            Delta_PSNR_dB = [Math]::Round(($gray.PSNR_dB - $clean.PSNR_dB), 4)
            Delta_LPIPS = [Math]::Round(($gray.LPIPS - $clean.LPIPS), 6)
        }
    }
    $csv = Join-Path $out 'paired.csv'
    $rows | Export-Csv -LiteralPath $csv -NoTypeInformation -Encoding UTF8
    $rows | Format-Table -AutoSize
    Write-Host "Results: $csv"
} finally {
    Pop-Location
}
