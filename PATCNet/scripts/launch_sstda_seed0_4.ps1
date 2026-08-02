param(
    [int[]]$Seeds = @(0, 1, 2, 3, 4),
    [string]$PythonExe = "D:\Software\Anaconda\envs\wxk_eeg_dl_win\python.exe"
)

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

$PatcnetRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$TrainScript = Join-Path $PatcnetRoot "baseline\SSTDA\train_SSTDA.py"
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogRoot = Join-Path $PatcnetRoot "experiments\launch_logs\SSTDA_seed0_4_$Stamp"
New-Item -ItemType Directory -Path $LogRoot -Force | Out-Null

$Datasets = @(
    @{ Name = "XW_30Chs_0p5_38hz"; Gpu = 0; BatchSize = 40 },
    @{ Name = "TY_250hz_new_full_0p5_38hz"; Gpu = 1; BatchSize = 64 }
)

$GpuUtil = @{}
$gpuLines = & nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits
foreach ($line in $gpuLines) {
    $parts = $line.Split(",").Trim()
    if ($parts.Count -ge 2) {
        $GpuUtil[[int]$parts[0]] = [int]$parts[1]
    }
}

$Manifest = @()
foreach ($dataset in $Datasets) {
    $gpuId = [int]$dataset.Gpu
    if ($GpuUtil.ContainsKey($gpuId) -and $GpuUtil[$gpuId] -gt 75) {
        throw "GPU $gpuId utilization is $($GpuUtil[$gpuId])%, above 75%; not launching new jobs on this GPU."
    }

    foreach ($seed in $Seeds) {
        $jobName = "SSTDA_$($dataset.Name)_seed$seed"
        $expName = "SSTDA_$($dataset.Name)_seed${seed}_full_loso_0p5_38hz"
        $stdout = Join-Path $LogRoot "$jobName.out.log"
        $stderr = Join-Path $LogRoot "$jobName.err.log"
        $argsList = @(
            "-u",
            $TrainScript,
            "--dataset", $dataset.Name,
            "--seed", "$seed",
            "--gpu-id", "$gpuId",
            "--exp-name", $expName,
            "--base-lr", "0.001",
            "--classifier-lr", "0.001",
            "--optimizer-weight-decay", "0.001",
            "--batch-size", "$($dataset.BatchSize)",
            "--epochs", "200",
            "--dropout", "0.5",
            "--patience", "30"
        )

        $proc = Start-Process `
            -FilePath $PythonExe `
            -ArgumentList $argsList `
            -WorkingDirectory $PatcnetRoot `
            -RedirectStandardOutput $stdout `
            -RedirectStandardError $stderr `
            -WindowStyle Hidden `
            -PassThru

        $Manifest += [PSCustomObject]@{
            pid = $proc.Id
            model = "SSTDA"
            dataset = $dataset.Name
            seed = $seed
            gpu_id = $gpuId
            batch_size = $dataset.BatchSize
            stdout = $stdout
            stderr = $stderr
        }
    }
}

$ManifestPath = Join-Path $LogRoot "manifest.csv"
$Manifest | Export-Csv -Path $ManifestPath -NoTypeInformation -Encoding UTF8

Write-Output "LOG_ROOT=$LogRoot"
Write-Output "MANIFEST=$ManifestPath"
$Manifest | Format-Table -AutoSize
