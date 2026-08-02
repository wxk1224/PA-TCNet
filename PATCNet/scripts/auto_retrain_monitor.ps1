param(
    [string]$RunId = "",
    [int]$PollSeconds = 60,
    [int]$RetryLimit = 2,
    [switch]$Once
)

$ErrorActionPreference = "Stop"

$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PatcnetRoot = Resolve-Path (Join-Path $ScriptRoot "..")
$RepoRoot = Resolve-Path (Join-Path $PatcnetRoot "..")
$LaunchLogsRoot = Join-Path $PatcnetRoot "experiments\launch_logs"

if ([string]::IsNullOrWhiteSpace($RunId)) {
    $latest = Get-ChildItem -Path $LaunchLogsRoot -Directory -Filter "all_comparison_seed0_4_*" |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if ($null -eq $latest) {
        throw "No all_comparison_seed0_4 launch log directory found."
    }
    $LogRoot = $latest.FullName
} else {
    $LogRoot = Join-Path $LaunchLogsRoot "all_comparison_seed0_4_$RunId"
}

$manifestPath = Join-Path $LogRoot "manifest.json"
$statusPath = Join-Path $LogRoot "status.json"
$statePath = Join-Path $LogRoot "auto_retrain_state.json"
$logsDir = Join-Path $LogRoot "logs"

function Write-MonitorLog {
    param([string]$Message)
    Write-Output ("[{0}] {1}" -f (Get-Date).ToString("s"), $Message)
}

function Read-JsonFile {
    param([string]$Path)
    return Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
}

function Save-JsonFile {
    param(
        [string]$Path,
        $Value
    )
    $tmpPath = "$Path.tmp"
    $Value | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $tmpPath -Encoding UTF8
    Move-Item -LiteralPath $tmpPath -Destination $Path -Force
}

function Read-Jobs {
    $jobs = Read-JsonFile -Path $statusPath
    if ($jobs -isnot [array]) {
        $jobs = @($jobs)
    }
    return @($jobs)
}

function Test-JobSuccessFromOutput {
    param([pscustomobject]$Job)

    $stdout = [string]$Job.Stdout
    if ([string]::IsNullOrWhiteSpace($stdout) -or -not (Test-Path -LiteralPath $stdout)) {
        return $false
    }

    try {
        $text = Get-Content -LiteralPath $stdout -Raw -ErrorAction Stop
        if ($text -match "\]\s+done(?:\s+dataset=|\s+targets=).*mean_acc=") {
            return $true
        }

        $matches = [regex]::Matches($text, "\[Finished\]\s+Final report saved to:\s*(.+)")
        if ($matches.Count -gt 0) {
            $reportPath = $matches[$matches.Count - 1].Groups[1].Value.Trim()
            if (-not [string]::IsNullOrWhiteSpace($reportPath) -and (Test-Path -LiteralPath $reportPath)) {
                return $true
            }
        }
    } catch {
        return $false
    }

    return $false
}

function Ensure-JobProperty {
    param(
        [pscustomobject]$Job,
        [string]$Name,
        $DefaultValue
    )

    if ($null -eq $Job.PSObject.Properties[$Name]) {
        $Job | Add-Member -NotePropertyName $Name -NotePropertyValue $DefaultValue
    }
}

function Get-SchedulerPid {
    $manifest = Read-JsonFile -Path $manifestPath
    if ($null -eq $manifest.SchedulerPid) {
        return $null
    }
    return [int]$manifest.SchedulerPid
}

function Test-ProcessAlive {
    param($PidValue)
    if ($null -eq $PidValue) {
        return $false
    }
    return $null -ne (Get-Process -Id ([int]$PidValue) -ErrorAction SilentlyContinue)
}

function Stop-SchedulerOnly {
    $pidValue = Get-SchedulerPid
    if (Test-ProcessAlive -PidValue $pidValue) {
        Write-MonitorLog "Stopping scheduler PID=$pidValue for status reconciliation; child training jobs are left running."
        Stop-Process -Id $pidValue -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 2
    }
}

function Start-SchedulerFromStatus {
    $manifest = Read-JsonFile -Path $manifestPath
    $schedulerScript = Join-Path $ScriptRoot "job_queue_scheduler.ps1"
    $gpuIds = "0,1"
    if ($manifest.GpuIds) {
        $gpuIds = (@($manifest.GpuIds) | ForEach-Object { [string]$_ }) -join ","
    }
    $threshold = if ($manifest.GpuBusyThreshold) { [string]$manifest.GpuBusyThreshold } else { "75" }
    $maxPerGpu = if ($manifest.MaxPerGpu) { [string]$manifest.MaxPerGpu } else { "5" }
    $maxTotal = if ($manifest.MaxTotal) { [string]$manifest.MaxTotal } else { "10" }
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $schedulerOut = Join-Path $LogRoot "scheduler.autoretrain_$stamp.out.log"
    $schedulerErr = Join-Path $LogRoot "scheduler.autoretrain_$stamp.err.log"

    $schedulerArgs = @(
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-File", $schedulerScript,
        "-QueuePath", $statusPath,
        "-StatusPath", $statusPath,
        "-GpuIds", $gpuIds,
        "-GpuBusyThreshold", $threshold,
        "-MaxPerGpu", $maxPerGpu,
        "-MaxTotal", $maxTotal
    )

    $scheduler = Start-Process `
        -FilePath "powershell.exe" `
        -ArgumentList $schedulerArgs `
        -WorkingDirectory $RepoRoot `
        -RedirectStandardOutput $schedulerOut `
        -RedirectStandardError $schedulerErr `
        -PassThru `
        -WindowStyle Hidden

    $manifest.SchedulerPid = $scheduler.Id
    Ensure-JobProperty -Job $manifest -Name "AutoRetrainLastSchedulerRestartAt" -DefaultValue ""
    Ensure-JobProperty -Job $manifest -Name "AutoRetrainLastSchedulerStdout" -DefaultValue ""
    Ensure-JobProperty -Job $manifest -Name "AutoRetrainLastSchedulerStderr" -DefaultValue ""
    $manifest.AutoRetrainLastSchedulerRestartAt = (Get-Date).ToString("s")
    $manifest.AutoRetrainLastSchedulerStdout = $schedulerOut
    $manifest.AutoRetrainLastSchedulerStderr = $schedulerErr
    Save-JsonFile -Path $manifestPath -Value $manifest
    Write-MonitorLog "Restarted scheduler PID=$($scheduler.Id) from reconciled status."
}

function Reconcile-FailedJobs {
    Stop-SchedulerOnly

    $jobs = Read-Jobs
    $changed = $false
    $requeued = 0
    $fixedCompleted = 0
    $failedFinal = 0

    foreach ($job in $jobs) {
        $status = [string]$job.Status
        if ($status -notin @("failed", "unknown", "completed_unknown")) {
            continue
        }

        Ensure-JobProperty -Job $job -Name "RetryCount" -DefaultValue 0
        Ensure-JobProperty -Job $job -Name "AutoRetrainNote" -DefaultValue ""

        if (Test-JobSuccessFromOutput -Job $job) {
            $job.Status = "completed"
            $job.EndedAt = if ($job.EndedAt) { $job.EndedAt } else { (Get-Date).ToString("s") }
            $job.AutoRetrainNote = "Marked completed because stdout/result file contains a final success marker."
            $fixedCompleted += 1
            $changed = $true
            continue
        }

        $retryCount = [int]$job.RetryCount
        if ($retryCount -lt $RetryLimit) {
            $nextRetry = $retryCount + 1
            Ensure-JobProperty -Job $job -Name "LastFailedStdout" -DefaultValue ""
            Ensure-JobProperty -Job $job -Name "LastFailedStderr" -DefaultValue ""
            $job.LastFailedStdout = [string]$job.Stdout
            $job.LastFailedStderr = [string]$job.Stderr
            $job.RetryCount = $nextRetry
            $job.Status = "pending"
            $job.Pid = $null
            $job.Gpu = $null
            $job.StartedAt = $null
            $job.EndedAt = $null
            $job.ExitCode = $null
            $job.ResolvedArgs = @()
            $job.Stdout = Join-Path $logsDir ("{0}.retry{1}.out.log" -f $job.Id, $nextRetry)
            $job.Stderr = Join-Path $logsDir ("{0}.retry{1}.err.log" -f $job.Id, $nextRetry)
            $job.AutoRetrainNote = "Requeued by auto_retrain_monitor retry $nextRetry/$RetryLimit."
            $requeued += 1
            $changed = $true
        } else {
            $job.Status = "failed_final"
            $job.AutoRetrainNote = "Retry limit reached by auto_retrain_monitor."
            $failedFinal += 1
            $changed = $true
        }
    }

    if ($changed) {
        Save-JsonFile -Path $statusPath -Value $jobs
    }

    $state = [pscustomobject]@{
        RunId = if ((Test-Path -LiteralPath $manifestPath)) { (Read-JsonFile -Path $manifestPath).RunId } else { $RunId }
        UpdatedAt = (Get-Date).ToString("s")
        FixedCompleted = $fixedCompleted
        Requeued = $requeued
        FailedFinal = $failedFinal
        RetryLimit = $RetryLimit
    }
    Save-JsonFile -Path $statePath -Value $state

    $jobsAfter = Read-Jobs
    $activeAfter = @($jobsAfter | Where-Object { $_.Status -in @("pending", "running") })
    if ($activeAfter.Count -gt 0) {
        Start-SchedulerFromStatus
    }

    Write-MonitorLog "Reconciled failed-like jobs: fixed_completed=$fixedCompleted requeued=$requeued failed_final=$failedFinal active_after=$($activeAfter.Count)."
}

if (-not (Test-Path -LiteralPath $manifestPath)) {
    throw "Manifest not found: $manifestPath"
}
if (-not (Test-Path -LiteralPath $statusPath)) {
    throw "Status not found: $statusPath"
}

Write-MonitorLog "Auto retrain monitor started. LogRoot=$LogRoot RetryLimit=$RetryLimit PollSeconds=$PollSeconds Once=$Once"

while ($true) {
    $jobs = Read-Jobs
    $failedLike = @($jobs | Where-Object { $_.Status -in @("failed", "unknown", "completed_unknown") })
    $active = @($jobs | Where-Object { $_.Status -in @("pending", "running") })
    $schedulerAlive = Test-ProcessAlive -PidValue (Get-SchedulerPid)

    if ($failedLike.Count -gt 0) {
        Write-MonitorLog "Detected $($failedLike.Count) failed-like jobs."
        Reconcile-FailedJobs
    } elseif ($active.Count -gt 0 -and -not $schedulerAlive) {
        Write-MonitorLog "Scheduler is not alive while active jobs remain; restarting from status."
        Start-SchedulerFromStatus
    } else {
        $groups = $jobs | Group-Object Status | Sort-Object Name | ForEach-Object { "{0}:{1}" -f $_.Name, $_.Count }
        Write-MonitorLog ("No reconciliation needed. Status " + ($groups -join " "))
    }

    if ($Once) {
        break
    }

    $jobs = Read-Jobs
    $active = @($jobs | Where-Object { $_.Status -in @("pending", "running") })
    $retryable = @($jobs | Where-Object {
        $retryCountForJob = 0
        if ($null -ne $_.PSObject.Properties["RetryCount"] -and $null -ne $_.RetryCount) {
            $retryCountForJob = [int]$_.RetryCount
        }
        $_.Status -in @("failed", "unknown", "completed_unknown") -and $retryCountForJob -lt $RetryLimit
    })
    if ($active.Count -eq 0 -and $retryable.Count -eq 0) {
        Write-MonitorLog "No active or retryable jobs remain; monitor exiting."
        break
    }

    Start-Sleep -Seconds $PollSeconds
}
