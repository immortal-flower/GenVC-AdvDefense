param(
    [string]$Python = 'C:\Users\Admin\.conda\envs\GVCC-5090\python.exe',
    [string]$DataRoot = 'D:\data\UVG',
    [string]$WanCheckpoint = '',
    [string]$Output = '',
    [string[]]$Sequences = @('Jockey', 'Bosphorus', 'HoneyBee'),
    [int]$NumGops = 3,
    [switch]$PreflightOnly
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
if (-not $WanCheckpoint) { $WanCheckpoint = Join-Path $PSScriptRoot 'Wan2.1-FLF2V-14B-720P' }
if (-not $Output) { $Output = Join-Path $PSScriptRoot 'results_720p\cross_video_transfer' }
$generator = Join-Path $PSScriptRoot 'generate_wan_boundary_pgd.py'
$codec = Join-Path $PSScriptRoot 'run_flf2v_experiment.py'
foreach ($file in @($Python, $generator, $codec)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing file: $file" }
}
foreach ($dir in @($DataRoot, $WanCheckpoint)) {
    if (-not (Test-Path -LiteralPath $dir -PathType Container)) { throw "Missing directory: $dir" }
}
if ($NumGops -lt 1) { throw 'NumGops must be positive' }

$sources = @{}
$frameBytes = [long]1920 * 1080 * 3 / 2
foreach ($seq in $Sequences) {
    $matches = @(Get-ChildItem -LiteralPath $DataRoot -File -Filter "${seq}_1920x1080_120fps_420_8bit_YUV.yuv")
    if ($matches.Count -ne 1) { throw "Expected one original 1080p YUV for ${seq}; found $($matches.Count)" }
    $file = $matches[0]
    if (($file.Length % $frameBytes) -ne 0) { throw "Invalid YUV420 byte length: $($file.FullName)" }
    $frames = [long]($file.Length / $frameBytes)
    $required = 32 * $NumGops + 1
    if ($frames -lt $required) { throw "${seq}: $frames frames, need $required" }
    $sources[$seq] = $file.FullName
    Write-Host "${seq}: $frames frames; source 1920x1080 -> evaluation 1280x720"
}
if ($PreflightOnly) { return }
$env:CUDA_VISIBLE_DEVICES = '0,1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$assets = Join-Path $Output 'candidates'
New-Item -ItemType Directory -Path $assets -Force | Out-Null
$rows = @()
Push-Location $repo
try {
    foreach ($seq in $Sequences) {
        for ($gop = 0; $gop -lt $NumGops; $gop++) {
            foreach ($group in @('clean', 'two', 'three')) {
                $name = "${seq}_gop${gop}_${group}"
                $metric = Join-Path $Output "native\$name\$seq\gop$gop\metrics.json"
                $candidate = Join-Path $assets "$name.npz"
                if (-not (Test-Path -LiteralPath $metric -PathType Leaf)) {
                    $extra = @('--attack', 'none')
                    if ($group -ne 'clean') {
                        if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
                            Write-Host "GENERATE $name"
                            & $Python -u $generator --data $sources[$seq] --wan_ckpt $WanCheckpoint `
                                --output $candidate --source_height 720 --source_width 1280 `
                                --height 256 --width 448 --source_frames 33 --frames 33 `
                                --start_gop $gop --objective $group --steps 8 --epsilon 4 `
                                --alpha 0.5 --beta 1 --seed 42
                            if ($LASTEXITCODE -ne 0) { throw "Candidate generation failed: $name" }
                        }
                        $extra = @('--attack', 'vae-pgd', '--attack_file', $candidate,
                            '--attack_scope', 'all', '--epsilon', '4')
                    }
                    Write-Host "CODEC $name"
                    & $Python -u $codec --data_dir $sources[$seq] --wan_ckpt $WanCheckpoint `
                        --output_dir (Join-Path $Output 'native') --run_name $name `
                        --sequences $seq --start_gop $gop --num_gops 1 `
                        --num_frames_per_gop 33 --height 720 --width 1280 `
                        --seed 42 --K 16384 --M 64 --steps 20 --ddim_tail 3 `
                        --ref_codec compressai --ref_quality 4 --defense none @extra
                    if ($LASTEXITCODE -ne 0) { throw "Normal codec failed: $name" }
                    if (-not (Test-Path -LiteralPath $metric -PathType Leaf)) { throw "Missing metrics: $metric" }
                } else { Write-Host "SKIP $name" }
                $m = Get-Content -LiteralPath $metric -Raw -Encoding UTF8 | ConvertFrom-Json
                $rows += [pscustomobject]@{
                    Sequence = $seq; GOP = $gop; Group = $group
                    PSNR_dB = [double]$m.PSNR_dB; Alex_LPIPS = [double]$m.LPIPS
                    BPP = [double]$m.BPP; Metrics = $metric
                }
                $rows | Export-Csv -LiteralPath (Join-Path $Output 'paired.csv') -NoTypeInformation -Encoding UTF8
            }
        }
    }
} finally { Pop-Location }
Write-Host "Completed $($rows.Count) cross-video evaluations: $(Join-Path $Output 'paired.csv')"
