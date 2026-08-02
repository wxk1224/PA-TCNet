param(
    [string]$RunId = "",
    [int]$Tail = 12
)

$ErrorActionPreference = "Stop"
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PatcnetRoot = Resolve-Path (Join-Path $ScriptRoot "..")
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
$blockedPath = Join-Path $LogRoot "blocked_models.json"

if (-not (Test-Path $manifestPath)) {
    throw "Manifest not found: $manifestPath"
}
if (-not (Test-Path $statusPath)) {
    throw "Status not found yet: $statusPath"
}

$manifest = Get-Content -Path $manifestPath -Raw | ConvertFrom-Json
$jobs = Get-Content -Path $statusPath -Raw | ConvertFrom-Json
if ($jobs -isnot [array]) {
    $jobs = @($jobs)
}

Write-Output "RunId: $($manifest.RunId)"
Write-Output "LogRoot: $LogRoot"
Write-Output "SchedulerPid: $($manifest.SchedulerPid)"

Write-Output ""
Write-Output "Job status:"
$jobs | Group-Object Status | Sort-Object Name | ForEach-Object {
    Write-Output ("  {0}: {1}" -f $_.Name, $_.Count)
}

Write-Output ""
Write-Output "GPU:"
try {
    & nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits
} catch {
    Write-Output "  nvidia-smi unavailable"
}

Write-Output ""
Write-Output "Running jobs:"
$running = @($jobs | Where-Object { $_.Status -eq "running" } | Sort-Object Gpu, StartedAt)
if ($running.Count -eq 0) {
    Write-Output "  none"
} else {
    $running | Select-Object Id,Model,Dataset,Seed,Gpu,Pid,StartedAt | Format-Table -AutoSize
}

Write-Output ""
Write-Output "Failed jobs:"
$failed = @($jobs | Where-Object { $_.Status -eq "failed" })
if ($failed.Count -eq 0) {
    Write-Output "  none"
} else {
    $failed | Select-Object Id,Model,Dataset,Seed,Gpu,Pid,ExitCode,Stderr | Format-Table -AutoSize
}

if (Test-Path $blockedPath) {
    $blocked = Get-Content -Path $blockedPath -Raw | ConvertFrom-Json
    if ($blocked) {
        Write-Output ""
        Write-Output "Blocked models:"
        $blocked | Select-Object Model,Status,Reason | Format-Table -AutoSize
    }
}

Write-Output ""
Write-Output "Recent output from running jobs:"
foreach ($job in $running) {
    Write-Output ""
    Write-Output ("--- {0} stdout ---" -f $job.Id)
    if (Test-Path $job.Stdout) {
        Get-Content -Path $job.Stdout -Tail $Tail
    } else {
        Write-Output "  no stdout yet"
    }
    Write-Output ("--- {0} stderr ---" -f $job.Id)
    if (Test-Path $job.Stderr) {
        Get-Content -Path $job.Stderr -Tail ([Math]::Min($Tail, 6))
    } else {
        Write-Output "  no stderr yet"
    }
}
