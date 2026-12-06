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
$tag = 'gvcc_native_spsa_jockey_v1'
Write-Host "Running native GVCC SPSA pilot: $Iterations updates, $($Iterations*2+1) full codec evaluations."
Write-Host 'The exact GVCC forward pass scores each query; SPSA estimates the perturbation update without backpropagating through hard codec choices.'
$log = '.\exp_flf2v\results_720p\gvcc_native_spsa_jockey_v1_assets\console.log'
New-Item -ItemType Directory -Path (Split-Path -Parent $log) -Force | Out-Null
$savedErrorAction = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $Python -X faulthandler -u '.\exp_flf2v\optimize_gvcc_blackbox_spsa.py' `
    --python $Python --data $Data --wan_ckpt $WanCkpt `
    --results_root '.\exp_flf2v\results_720p' --tag $tag `
    --iterations $Iterations --epsilon_pixels 4 --alpha_pixels 0.5 `
    --spsa_scale 0.5 --seed 42 2>&1 | Tee-Object -FilePath $log
$code = $LASTEXITCODE
$ErrorActionPreference = $savedErrorAction
if ($code -ne 0) { throw "Native GVCC SPSA pilot failed (exit $code). See $log and preserve spsa_progress.json." }
