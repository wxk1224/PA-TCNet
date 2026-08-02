param(
    [string]$RunId = ""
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

if (-not (Test-Path $manifestPath)) {
    throw "Manifest not found: $manifestPath"
}

$manifest = Get-Content -Path $manifestPath -Raw | ConvertFrom-Json
$stopped = @()

if ($manifest.SchedulerPid) {
    $proc = Get-Process -Id ([int]$manifest.SchedulerPid) -ErrorAction SilentlyContinue
    if ($null -ne $proc) {
        Stop-Process -Id $proc.Id -Force
        $stopped += [pscustomobject]@{ Kind = "scheduler"; Pid = $proc.Id; Id = $manifest.LaunchName }
    }
}

if (Test-Path $statusPath) {
    $jobs = Get-Content -Path $statusPath -Raw | ConvertFrom-Json
    if ($jobs -isnot [array]) {
        $jobs = @($jobs)
    }
    foreach ($job in $jobs) {
        if ($job.Status -eq "running" -and $job.Pid) {
            $proc = Get-Process -Id ([int]$job.Pid) -ErrorAction SilentlyContinue
            if ($null -ne $proc) {
                Stop-Process -Id $proc.Id -Force
                $job.Status = "stopped"
                $job.EndedAt = (Get-Date).ToString("s")
                $stopped += [pscustomobject]@{ Kind = "job"; Pid = $proc.Id; Id = $job.Id }
            }
        }
    }
    $jobs | ConvertTo-Json -Depth 8 | Set-Content -Path $statusPath -Encoding UTF8
}

Write-Output "LogRoot: $LogRoot"
if ($stopped.Count -eq 0) {
    Write-Output "No running scheduler/job process was found."
} else {
    Write-Output "Stopped processes:"
    $stopped | Format-Table -AutoSize
}
