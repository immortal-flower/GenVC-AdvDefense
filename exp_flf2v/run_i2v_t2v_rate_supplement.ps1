param(
    [string]$Python = 'C:\Users\Admin\.conda\envs\GVCC-5090\python.exe',
    [string]$Data = 'D:\data\UVG',
    [string]$RunTag = (Get-Date -Format 'yyyyMMdd_HHmmss'),
    [string]$I2VCheckpoint = '',
    [string]$T2VCheckpoint = ''
)

$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python environment not found: $Python"
}
if (-not (Test-Path -LiteralPath $Data -PathType Container)) {
    throw "UVG data directory not found: $Data"
}
$uvgFiles = @(Get-ChildItem -LiteralPath $Data -Filter '*.yuv' -File -Recurse)
if ($uvgFiles.Count -lt 7) {
    throw "Expected the seven UVG YUV sequences under $Data, found $($uvgFiles.Count) files."
}

function Test-I2VCheckpoint([string]$Path) {
    $required = @(
        'config.json',
        'diffusion_pytorch_model.safetensors.index.json',
        'models_t5_umt5-xxl-enc-bf16.pth',
        'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth',
        'Wan2.1_VAE.pth'
    )
    foreach ($name in $required) {
        if (-not (Test-Path -LiteralPath (Join-Path $Path $name) -PathType Leaf)) { return $false }
    }
    return @((Get-ChildItem -LiteralPath $Path -Filter 'diffusion_pytorch_model-*-of-00007.safetensors' -File -ErrorAction SilentlyContinue)).Count -eq 7
}

function Test-T2VCheckpoint([string]$Path) {
    $required = @(
        'model_index.json',
        'transformer\config.json',
        'text_encoder\config.json',
        'vae\config.json',
        'tokenizer\tokenizer_config.json'
    )
    foreach ($name in $required) {
        if (-not (Test-Path -LiteralPath (Join-Path $Path $name) -PathType Leaf)) { return $false }
    }
    foreach ($component in 'transformer', 'text_encoder', 'vae') {
        if (@((Get-ChildItem -LiteralPath (Join-Path $Path $component) -Filter '*.safetensors' -File -Recurse -ErrorAction SilentlyContinue)).Count -eq 0) {
            return $false
        }
    }
    return $true
}

if (-not $I2VCheckpoint) {
    $I2VCheckpoint = Join-Path $Root 'exp_i2v\Wan2.1-I2V-14B-720P'
    $existing = Join-Path $Root 'checkpoints\Wan2.1-I2V-14B-720P'
    if ((Test-Path -LiteralPath $existing -PathType Container) -and (Test-I2VCheckpoint $existing)) {
        $I2VCheckpoint = $existing
    }
}
if (-not $T2VCheckpoint) {
    $T2VCheckpoint = Join-Path $Root 'exp_t2v\Wan2.1-T2V-1.3B-Diffusers'
    $existing = Join-Path $Root 'checkpoints\Wan2.1-T2V-1.3B-Diffusers'
    if ((Test-Path -LiteralPath $existing -PathType Container) -and (Test-T2VCheckpoint $existing)) {
        $T2VCheckpoint = $existing
    }
}

if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    throw 'nvidia-smi is unavailable. Check that the NVIDIA driver is installed.'
}
& nvidia-smi --query-gpu=name,memory.total --format=csv
if ($LASTEXITCODE -ne 0) { throw 'Could not query NVIDIA GPUs.' }

$missingGiB = 0.0
if (-not (Test-I2VCheckpoint $I2VCheckpoint)) { $missingGiB += 82.3 }
if (-not (Test-T2VCheckpoint $T2VCheckpoint)) { $missingGiB += 28.9 }
$drive = [System.IO.Path]::GetPathRoot($Root).Substring(0, 1)
$freeGiB = (Get-PSDrive -Name $drive).Free / 1GB
$requiredGiB = $missingGiB + 12
if ($freeGiB -lt $requiredGiB) {
    throw ('Insufficient free space on {0}: {1:N1} GiB available, about {2:N1} GiB required for missing checkpoints plus run outputs.' -f $drive, $freeGiB, $requiredGiB)
}

if (-not (Test-I2VCheckpoint $I2VCheckpoint) -or -not (Test-T2VCheckpoint $T2VCheckpoint)) {
    $null = & $Python -c 'import importlib.util,sys; sys.exit(0 if importlib.util.find_spec("huggingface_hub") else 1)'
    $hfHubImportExit = $LASTEXITCODE
    if ($hfHubImportExit -ne 0) {
        & $Python -m pip install 'huggingface_hub[cli]'
        if ($LASTEXITCODE -ne 0) { throw 'Could not install huggingface_hub.' }
    }
    $null = & $Python -c 'import importlib.util,sys; sys.exit(0 if importlib.util.find_spec("modelscope") else 1)'
    $modelScopeImportExit = $LASTEXITCODE
    if ($modelScopeImportExit -ne 0) {
        Write-Host 'Installing ModelScope downloader in the selected Python environment.'
        & $Python -m pip install modelscope -i 'https://pypi.tuna.tsinghua.edu.cn/simple'
        if ($LASTEXITCODE -ne 0) { Write-Warning 'ModelScope package installation failed; Hugging Face will still be tried.' }
    }
}

function Get-CheckpointSnapshot([string]$Repo, [string]$Target) {
    New-Item -ItemType Directory -Path $Target -Force | Out-Null
    $modelScopeExit = 9009
    $pythonRoot = Split-Path -Parent $Python
    $modelScopeExe = Join-Path $pythonRoot 'Scripts\modelscope.exe'
    if (Test-Path -LiteralPath $modelScopeExe -PathType Leaf) {
        Write-Host "Trying ModelScope mirror for $Repo (partial files are kept for resume)."
        & $modelScopeExe download --model $Repo --local_dir $Target
        $modelScopeExit = $LASTEXITCODE
        if ($modelScopeExit -eq 0) {
            $complete = if ($Repo -like '*I2V*') { Test-I2VCheckpoint $Target } else { Test-T2VCheckpoint $Target }
            if ($complete) { return }
            Write-Warning 'ModelScope command completed but required checkpoint files are still missing; trying Hugging Face.'
        } else {
            Write-Warning "ModelScope download exited with code $modelScopeExit; trying Hugging Face."
        }
    } else {
        Write-Warning 'ModelScope CLI is unavailable; trying Hugging Face directly.'
    }

    $env:GVCC_HF_REPO = $Repo
    $env:GVCC_HF_TARGET = $Target
    & $Python -c "import os; from huggingface_hub import snapshot_download; snapshot_download(repo_id=os.environ['GVCC_HF_REPO'], local_dir=os.environ['GVCC_HF_TARGET'], max_workers=1)"
    $hfExit = $LASTEXITCODE
    $hfComplete = if ($Repo -like '*I2V*') { Test-I2VCheckpoint $Target } else { Test-T2VCheckpoint $Target }
    if ($hfExit -ne 0 -or -not $hfComplete) {
        throw "Checkpoint download failed for $Repo from both sources (ModelScope exit $modelScopeExit, Hugging Face exit $hfExit). Check network access to modelscope.cn; then rerun this script to resume partial files."
    }
}

if (-not (Test-I2VCheckpoint $I2VCheckpoint)) {
    Write-Host "Downloading I2V checkpoint to $I2VCheckpoint"
    Get-CheckpointSnapshot 'Wan-AI/Wan2.1-I2V-14B-720P' $I2VCheckpoint
    if (-not (Test-I2VCheckpoint $I2VCheckpoint)) { throw 'I2V download finished but required model files are missing.' }
}
if (-not (Test-T2VCheckpoint $T2VCheckpoint)) {
    Write-Host "Downloading T2V checkpoint to $T2VCheckpoint"
    Get-CheckpointSnapshot 'Wan-AI/Wan2.1-T2V-1.3B-Diffusers' $T2VCheckpoint
    if (-not (Test-T2VCheckpoint $T2VCheckpoint)) { throw 'T2V download finished but required model files are missing.' }
}

$i2vRaw = Join-Path $Root "exp_i2v\results_rate_$RunTag"
$i2vCompare = Join-Path $Root "exp_i2v\rate_comparison_$RunTag"
$t2vRaw = Join-Path $Root "exp_t2v\results_rate_$RunTag"
$t2vCompare = Join-Path $Root "exp_t2v\rate_comparison_$RunTag"
foreach ($path in @($i2vRaw, $i2vCompare, $t2vRaw, $t2vCompare)) {
    if (Test-Path -LiteralPath $path) { throw "Output already exists, preserving it: $path. Choose another -RunTag." }
}

$env:CUDA_VISIBLE_DEVICES = '0,1'
$env:PYTHONIOENCODING = 'utf-8'

function Invoke-PythonLogged([string[]]$Arguments, [string]$LogPath) {
    $previousErrorActionPreference = $ErrorActionPreference
    try {
        # Windows PowerShell may turn native stderr lines into terminating errors
        # when ErrorActionPreference is Stop. Keep the output in the log and use
        # the process exit code below to decide whether the run actually failed.
        $ErrorActionPreference = 'Continue'
        & $Python @Arguments 2>&1 | Tee-Object -FilePath $LogPath | Out-Host
        $processExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }
    return $processExitCode
}

$i2vLog = Join-Path $Root "exp_i2v\rate_$RunTag.log"
$i2vArgs = @(
    '-u', (Join-Path $Root 'exp_i2v\run_uvg_chained_gop.py'),
    '--wan_ckpt', $I2VCheckpoint,
    '--data_dir', $Data,
    '--output_dir', $i2vRaw,
    '--num_frames_per_gop', '33', '--num_gops', '3',
    '--height', '720', '--width', '1280',
    '--M', '64', '--M_tail', '128', '--tail_latent_frames', '2',
    '--K', '16384', '--steps', '20', '--ddim_tail', '3',
    '--g_scale', '3.0', '--seed', '42', '--dual_gpu'
)
Write-Host "Running I2V UVG. Log: $i2vLog"
$i2vExitCode = Invoke-PythonLogged -Arguments $i2vArgs -LogPath $i2vLog
if ($i2vExitCode -ne 0) { throw "I2V experiment failed with exit code $i2vExitCode. See $i2vLog; raw files are preserved at $i2vRaw" }

$compareScript = Join-Path $Root 'exp_flf2v\compare_i2v_t2v_rates.py'
$i2vCompareArgs = @('-u', $compareScript, '--mode', 'i2v', '--input', $i2vRaw,
                    '--output', $i2vCompare, '--width', '1280', '--height', '720')
$i2vCompareLog = Join-Path $Root "exp_i2v\rate_compare_$RunTag.log"
$i2vCompareExitCode = Invoke-PythonLogged -Arguments $i2vCompareArgs -LogPath $i2vCompareLog
if ($i2vCompareExitCode -ne 0) { throw "I2V rate comparison failed. See $i2vCompareLog; raw files are preserved at $i2vRaw" }

$t2vLog = Join-Path $Root "exp_t2v\rate_$RunTag.log"
$t2vArgs = @(
    '-u', (Join-Path $Root 'exp_t2v\run_t2v_experiment.py'),
    '--wan_ckpt', $T2VCheckpoint,
    '--data_dir', $Data,
    '--output_dir', $t2vRaw,
    '--num_frames', '33', '--num_gops', '3',
    '--height', '480', '--width', '832',
    '--M', '64', '--K', '16384', '--steps', '20', '--ddim_tail', '3',
    '--g_scale', '3.0', '--guidance_scale', '1.0', '--flow_shift', '3.0', '--seed', '42'
)
Write-Host "Running T2V UVG. Log: $t2vLog"
$t2vExitCode = Invoke-PythonLogged -Arguments $t2vArgs -LogPath $t2vLog
if ($t2vExitCode -ne 0) { throw "T2V experiment failed with exit code $t2vExitCode. See $t2vLog; raw files are preserved at $t2vRaw" }

$t2vCompareArgs = @('-u', $compareScript, '--mode', 't2v', '--input', $t2vRaw,
                    '--output', $t2vCompare, '--width', '832', '--height', '480')
$t2vCompareLog = Join-Path $Root "exp_t2v\rate_compare_$RunTag.log"
$t2vCompareExitCode = Invoke-PythonLogged -Arguments $t2vCompareArgs -LogPath $t2vCompareLog
if ($t2vCompareExitCode -ne 0) { throw "T2V rate comparison failed. See $t2vCompareLog; raw files are preserved at $t2vRaw" }

Write-Host "I2V summary: $(Join-Path $i2vCompare 'summary.json')"
Write-Host "T2V summary: $(Join-Path $t2vCompare 'summary.json')"
