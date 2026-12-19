[CmdletBinding()]
param(
    [string]$Python = 'C:\Users\Admin\.conda\envs\GVCC-5090\python.exe',
    [string]$Data = 'D:\yzb and lmk\dataset-720P\UVG\Beauty_720p.yuv',
    [string]$Weights,
    [string]$SavedRun,
    [string]$Sequence = 'Beauty',
    [int[]]$Gops = @(0, 1, 2)
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
if (-not $Weights) { $Weights = Join-Path $PSScriptRoot 'Wan2.1-FLF2V-14B-720P' }
if (-not $SavedRun) {
    $SavedRun = Join-Path $PSScriptRoot 'results_720p\anchor_sensitivity_20261219_210821_575'
}
$runner = Join-Path $PSScriptRoot 'measure_flf2v_attention.py'
$base = Join-Path $PSScriptRoot 'run_flf2v_experiment.py'
foreach ($p in @($Python, $Data, $Weights, $SavedRun, $runner, $base)) {
    if (-not (Test-Path -LiteralPath $p)) { throw "Missing: $p" }
}
foreach ($flag in @('--reuse_codebook', '--grayscale_anchor_control')) {
    if (-not (Select-String -LiteralPath $base -SimpleMatch $flag -Quiet)) {
        throw "Missing runner option: $flag"
    }
}
$Python = (Resolve-Path -LiteralPath $Python).Path
$Data = (Resolve-Path -LiteralPath $Data).Path
$Weights = (Resolve-Path -LiteralPath $Weights).Path
$SavedRun = (Resolve-Path -LiteralPath $SavedRun).Path
$out = Join-Path $PSScriptRoot ('results_720p\saved_attention_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
foreach ($g in $Gops) {
    if ($g -lt 0) { throw 'GOP must be nonnegative' }
    foreach ($file in @('metrics.json', 'codebook.tdcm')) {
        $p = Join-Path $SavedRun "clean\$Sequence\gop$g\$file"
        if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { throw "Missing: $p" }
    }
}
$common = @(
    '--data_dir', $Data, '--wan_ckpt', $Weights, '--output_dir', $out,
    '--sequences', $Sequence, '--num_frames_per_gop', '33', '--num_gops', '1',
    '--seed', '42', '--K', '16384', '--M', '64', '--steps', '20', '--ddim_tail', '3',
    '--attack', 'none', '--defense', 'none', '--ref_codec', 'gt'
)
Push-Location -LiteralPath $repo
try {
    foreach ($g in $Gops) {
        $book = Join-Path $SavedRun "clean\$Sequence\gop$g\codebook.tdcm"
        foreach ($group in @('clean', 'gray')) {
            $name = "${group}_gop$g"
            $json = Join-Path $out "$name-attention.json"
            $opts = $common + @('--start_gop', "$g", '--run_name', $name,
                '--reuse_codebook', $book, '--diagnostic-out', $json)
            if ($group -eq 'gray') { $opts += '--grayscale_anchor_control' }
            & $Python -u $runner @opts
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $json)) {
                throw "Measurement failed: $name. Partial results: $out"
            }
        }
    }
    Write-Host "Attention reports: $out"
} finally {
    Pop-Location
}
