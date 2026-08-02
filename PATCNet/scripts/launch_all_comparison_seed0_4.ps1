param(
    [string]$RunId = "",
    [string]$Python = "D:\Software\Anaconda\envs\wxk_eeg_dl_win\python.exe",
    [int[]]$GpuIds = @(0, 1),
    [int]$GpuBusyThreshold = 75,
    [int]$MaxPerGpu = 5,
    [int]$MaxTotal = 10
)

$ErrorActionPreference = "Stop"

$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PatcnetRoot = Resolve-Path (Join-Path $ScriptRoot "..")
$RepoRoot = Resolve-Path (Join-Path $PatcnetRoot "..")

if ([string]::IsNullOrWhiteSpace($RunId)) {
    $RunId = Get-Date -Format "yyyyMMdd_HHmmss"
}

$LaunchName = "all_comparison_seed0_4_$RunId"
$LogRoot = Join-Path $PatcnetRoot "experiments\launch_logs\$LaunchName"
$LogsDir = Join-Path $LogRoot "logs"
New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null

$queuePath = Join-Path $LogRoot "queue.json"
$statusPath = Join-Path $LogRoot "status.json"
$manifestPath = Join-Path $LogRoot "manifest.json"
$blockedPath = Join-Path $LogRoot "blocked_models.json"
$schedulerOut = Join-Path $LogRoot "scheduler.out.log"
$schedulerErr = Join-Path $LogRoot "scheduler.err.log"

$datasets = @(
    [pscustomobject]@{ Name = "XW_30Chs_0p5_38hz"; Short = "XW"; Batch = 40 },
    [pscustomobject]@{ Name = "TY_250hz_new_full_0p5_38hz"; Short = "TY"; Batch = 64 }
)
$seeds = 0..4
$jobs = @()

function Add-QueueJob {
    param(
        [string]$Model,
        [string]$Dataset,
        [int]$Seed,
        [string]$Script,
        [string[]]$ArgList
    )
    $jobId = "{0}_{1}_seed{2}" -f $Model.Replace("-", "_"), $Dataset, $Seed
    $safeId = $jobId -replace "[^A-Za-z0-9_.-]", "_"
    $scriptPath = Join-Path $RepoRoot $Script
    $fullArgs = @($scriptPath) + $ArgList
    $script:jobs += [pscustomobject]@{
        Id = $safeId
        Model = $Model
        Dataset = $Dataset
        Seed = $Seed
        Python = $Python
        WorkDir = [string]$RepoRoot
        Args = $fullArgs
        Status = "pending"
        Pid = $null
        Gpu = $null
        StartedAt = $null
        EndedAt = $null
        ExitCode = $null
        Stdout = (Join-Path $LogsDir "$safeId.out.log")
        Stderr = (Join-Path $LogsDir "$safeId.err.log")
        ResolvedArgs = @()
    }
}

$supervisedModels = @(
    "EEGNet",
    "ShallowConvNet",
    "IFNet",
    "EEGConformer",
    "MSCFormer",
    "DBConformer",
    "SlimSeiz"
)

foreach ($dataset in $datasets) {
    foreach ($seed in $seeds) {
        foreach ($model in $supervisedModels) {
            Add-QueueJob `
                -Model $model `
                -Dataset $dataset.Name `
                -Seed $seed `
                -Script "PATCNet\baseline\run_supervised_baseline.py" `
                -ArgList @(
                    "--model", $model,
                    "--dataset", $dataset.Name,
                    "--seed", [string]$seed,
                    "--subjects", "all",
                    "--epochs", "200",
                    "--batch-size", [string]$dataset.Batch,
                    "--lr", "0.001",
                    "--dropout", "0.5",
                    "--patience", "30",
                    "--gpu-id", "{GPU}"
                )
        }

        Add-QueueJob `
            -Model "UA-DANN" `
            -Dataset $dataset.Name `
            -Seed $seed `
            -Script "PATCNet\baseline\UA_DANN\train_UADANN.py" `
            -ArgList @(
                "--dataset", $dataset.Name,
                "--seed", [string]$seed,
                "--epochs", "200",
                "--batch-size", [string]$dataset.Batch,
                "--lr", "0.001",
                "--weight-decay", "0.001",
                "--dropout", "0.5",
                "--patience", "30",
                "--gpu-id", "{GPU}",
                "--exp-name", "UADAAN_$($dataset.Short)_seed$($seed)_full_loso_0p5_38hz"
            )

        Add-QueueJob `
            -Model "SSTDA" `
            -Dataset $dataset.Name `
            -Seed $seed `
            -Script "PATCNet\baseline\SSTDA\train_SSTDA.py" `
            -ArgList @(
                "--dataset", $dataset.Name,
                "--seed", [string]$seed,
                "--epochs", "200",
                "--batch-size", [string]$dataset.Batch,
                "--base-lr", "0.001",
                "--classifier-lr", "0.001",
                "--optimizer-weight-decay", "0.001",
                "--dropout", "0.5",
                "--patience", "30",
                "--gpu-id", "{GPU}",
                "--exp-name", "SSTDA_$($dataset.Short)_seed$($seed)_full_loso_0p5_38hz"
            )

        Add-QueueJob `
            -Model "SSAS" `
            -Dataset $dataset.Name `
            -Seed $seed `
            -Script "PATCNet\baseline\SSAS\run_stroke_ssas.py" `
            -ArgList @(
                "--dataset", $dataset.Name,
                "--seed", [string]$seed,
                "--subjects", "all",
                "--epochs", "200",
                "--selection-epochs", "20",
                "--batch-size", [string]$dataset.Batch,
                "--lr", "0.001",
                "--dropout", "0.5",
                "--patience", "30",
                "--gpu-id", "{GPU}"
            )

        Add-QueueJob `
            -Model "MSD-DDA" `
            -Dataset $dataset.Name `
            -Seed $seed `
            -Script "PATCNet\baseline\MSD-DDA-main\run_stroke_msd_dda.py" `
            -ArgList @(
                "--dataset", $dataset.Name,
                "--seed", [string]$seed,
                "--subjects", "all",
                "--epochs", "200",
                "--batch-size", [string]$dataset.Batch,
                "--lr", "0.001",
                "--dropout", "0.5",
                "--patience", "30",
                "--gpu-id", "{GPU}"
            )

        Add-QueueJob `
            -Model "RMETNet" `
            -Dataset $dataset.Name `
            -Seed $seed `
            -Script "PATCNet\baseline\RMETNet-master\run_stroke_rmetnet.py" `
            -ArgList @(
                "--dataset", $dataset.Name,
                "--seed", [string]$seed,
                "--subjects", "all",
                "--epochs", "200",
                "--batch-size", [string]$dataset.Batch,
                "--lr", "0.001",
                "--dropout", "0.5",
                "--patience", "30",
                "--gpu-id", "{GPU}"
            )
    }
}

$jobs | ConvertTo-Json -Depth 8 | Set-Content -Path $queuePath -Encoding UTF8
"[]" | Set-Content -Path $blockedPath -Encoding UTF8

$schedulerScript = Join-Path $ScriptRoot "job_queue_scheduler.ps1"
$schedulerArgs = @(
    "-NoProfile",
    "-ExecutionPolicy", "Bypass",
    "-File", $schedulerScript,
    "-QueuePath", $queuePath,
    "-StatusPath", $statusPath,
    "-GpuIds", ($GpuIds -join ","),
    "-GpuBusyThreshold", [string]$GpuBusyThreshold,
    "-MaxPerGpu", [string]$MaxPerGpu,
    "-MaxTotal", [string]$MaxTotal
)

$scheduler = Start-Process `
    -FilePath "powershell.exe" `
    -ArgumentList $schedulerArgs `
    -WorkingDirectory $RepoRoot `
    -RedirectStandardOutput $schedulerOut `
    -RedirectStandardError $schedulerErr `
    -PassThru `
    -WindowStyle Hidden

$manifest = [pscustomobject]@{
    RunId = $RunId
    LaunchName = $LaunchName
    LogRoot = [string]$LogRoot
    QueuePath = [string]$queuePath
    StatusPath = [string]$statusPath
    BlockedPath = [string]$blockedPath
    SchedulerPid = $scheduler.Id
    StartedAt = (Get-Date).ToString("s")
    TotalJobs = $jobs.Count
    ModelsLaunched = @($supervisedModels + @("UA-DANN", "SSTDA", "SSAS", "MSD-DDA", "RMETNet"))
    ModelsBlocked = @()
    Datasets = @($datasets | ForEach-Object { $_.Name })
    Seeds = @($seeds)
    GpuIds = @($GpuIds)
    GpuBusyThreshold = $GpuBusyThreshold
    MaxPerGpu = $MaxPerGpu
    MaxTotal = $MaxTotal
}
$manifest | ConvertTo-Json -Depth 8 | Set-Content -Path $manifestPath -Encoding UTF8

Write-Output "Started scheduler PID: $($scheduler.Id)"
Write-Output "RunId: $RunId"
Write-Output "LogRoot: $LogRoot"
Write-Output "StatusPath: $statusPath"
Write-Output "Queued jobs: $($jobs.Count)"
Write-Output "Blocked models: none"
