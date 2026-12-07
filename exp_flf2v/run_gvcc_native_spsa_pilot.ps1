param(
    [string]$Python = 'C:\Users\Admin\.conda\envs\GVCC-5090\python.exe',
    [string]$Data = 'D:\yzb and lmk\dataset-720P\UVG\Jockey_720p.yuv',
    [string]$WanCkpt = '.\exp_flf2v\Wan2.1-FLF2V-14B-720P',
    [int]$Iterations = 3
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
foreach ($path in @($Python, $Data, (Join-Path $WanCkpt 'Wan2.1_VAE.pth'))) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing required file: $path" }
}
$env:CUDA_VISIBLE_DEVICES = '0,1'
$logRunner = Join-Path $PSScriptRoot 'run_with_combined_output.py'
$tag = 'gvcc_native_spsa_jockey_v1'
Write-Host "Running VAE-LPIPS optimization, then native GVCC SPSA: $Iterations SPSA updates."
Write-Host 'The exact GVCC forward pass scores each query; SPSA estimates the perturbation update without backpropagating through hard codec choices.'
$vaeTag = 'vae_lpips_jockey_gop0_v2'
$vaeAssets = ".\exp_flf2v\results_720p\${vaeTag}_assets"
New-Item -ItemType Directory -Path $vaeAssets -Force | Out-Null
$zero = Join-Path $vaeAssets 'zero.npz'
& $Python -c "import numpy as np; np.savez_compressed(r'$zero', delta=np.zeros((33,720,1280,3), np.float32))"
if ($LASTEXITCODE -ne 0) { throw 'Could not create the zero-start VAE LPIPS initializer.' }
$vaeLog = Join-Path $vaeAssets 'generation.log'
$savedErrorAction = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $Python -u $logRunner '.\exp_flf2v\generate_vae_warmstart.py' `
    --data $Data --vae (Join-Path $WanCkpt 'Wan2.1_VAE.pth') `
    --initial $zero --output $vaeAssets --direct_rgb --fresh_rgb_rounds 20 44 `
    --temporal_window 5 --perceptual_lpips 2>&1 | Tee-Object -FilePath $vaeLog
$vaeCode = $LASTEXITCODE
$ErrorActionPreference = $savedErrorAction
if ($vaeCode -ne 0) { throw "VAE-LPIPS candidate generation failed (exit $vaeCode); inspect $vaeLog." }
$codecLog = Join-Path $vaeAssets 'native_acceptance.log'
$codecRuns = @('eps4_r20_candidate', 'eps4_r44_candidate')
foreach ($case in $codecRuns) {
    $asset = Join-Path $vaeAssets ($case + '.npz')
    if (-not (Test-Path -LiteralPath $asset -PathType Leaf)) { throw "Missing generated candidate: $asset" }
    $savedErrorAction = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $Python -u $logRunner '.\exp_flf2v\run_flf2v_experiment.py' `
        --wan_ckpt $WanCkpt --data_dir $Data --output_dir '.\exp_flf2v\results_720p' `
        --run_name ($vaeTag + '_' + $case) `
        --num_frames_per_gop 33 --num_gops 1 --height 720 --width 1280 `
        --M 64 --K 16384 --steps 20 --ddim_tail 3 --g_scale 3.0 `
        --ref_codec compressai --ref_quality 4 --seed 42 --sequences Jockey `
        --attack vae-pgd --attack_file $asset --epsilon 4 --attack_scope all `
        --defense none --input_attack_diagnostics 2>&1 | Tee-Object -FilePath $codecLog -Append
    $codecCode = $LASTEXITCODE
    $ErrorActionPreference = $savedErrorAction
    if ($codecCode -ne 0) { throw "Native GVCC acceptance failed for $case; inspect $codecLog." }
}
$log = '.\exp_flf2v\results_720p\gvcc_native_spsa_jockey_v1_assets\console.log'
New-Item -ItemType Directory -Path (Split-Path -Parent $log) -Force | Out-Null
$savedErrorAction = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $Python -u $logRunner '.\exp_flf2v\optimize_gvcc_blackbox_spsa.py' `
    --python $Python --data $Data --wan_ckpt $WanCkpt `
    --results_root '.\exp_flf2v\results_720p' --tag $tag `
    --iterations $Iterations --epsilon_pixels 4 --alpha_pixels 0.5 `
    --spsa_scale 0.5 --seed 42 2>&1 | Tee-Object -FilePath $log
$code = $LASTEXITCODE
$ErrorActionPreference = $savedErrorAction
if ($code -ne 0) { throw "Native GVCC SPSA pilot failed (exit $code). See $log and preserve spsa_progress.json." }
