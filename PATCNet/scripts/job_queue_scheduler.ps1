param(
    [Parameter(Mandatory = $true)][string]$QueuePath,
    [Parameter(Mandatory = $true)][string]$StatusPath,
    [string]$GpuIds = "0,1",
    [int]$GpuBusyThreshold = 75,
    [int]$MaxPerGpu = 5,
    [int]$MaxTotal = 10,
    [int]$PollSeconds = 30
)

$ErrorActionPreference = "Stop"
$GpuIdArray = @($GpuIds -split "," | Where-Object { $_ -ne "" } | ForEach-Object { [int]$_.Trim() })

function Save-Status {
    param([array]$Jobs)
    $tmpPath = "$StatusPath.tmp"
    $Jobs | ConvertTo-Json -Depth 8 | Set-Content -Path $tmpPath -Encoding UTF8
    Move-Item -Path $tmpPath -Destination $StatusPath -Force
}

function Get-GpuStats {
    $stats = @{}
    try {
        $lines = & nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits
        foreach ($line in $lines) {
            $parts = $line.Split(",") | ForEach-Object { $_.Trim() }
            if ($parts.Count -ge 4) {
                $idx = [int]$parts[0]
                $util = [int]$parts[1]
                $memUsed = [double]$parts[2]
                $memTotal = [double]$parts[3]
                $memPct = if ($memTotal -gt 0) { [math]::Round(100.0 * $memUsed / $memTotal, 2) } else { 0.0 }
                $stats[$idx] = [pscustomobject]@{
                    Index = $idx
                    Util = $util
                    MemoryPercent = $memPct
                    MemoryUsed = $memUsed
                    MemoryTotal = $memTotal
                }
            }
        }
    } catch {
        foreach ($gpu in $GpuIdArray) {
            $stats[$gpu] = [pscustomobject]@{
                Index = $gpu
                Util = 0
                MemoryPercent = 0.0
                MemoryUsed = 0
                MemoryTotal = 1
            }
        }
    }
    return $stats
}

function Get-RunningCountByGpu {
    param([array]$Jobs)
    $counts = @{}
    foreach ($gpu in $GpuIdArray) {
        $counts[$gpu] = 0
    }
    foreach ($job in $Jobs) {
        if ($job.Status -eq "running" -and $null -ne $job.Gpu) {
            $gpu = [int]$job.Gpu
            if (-not $counts.ContainsKey($gpu)) {
                $counts[$gpu] = 0
            }
            $counts[$gpu] += 1
        }
    }
    return $counts
}

function Launch-Job {
    param(
        [pscustomobject]$Job,
        [int]$Gpu
    )
    $args = @()
    foreach ($arg in $Job.Args) {
        $args += ($arg -replace "\{GPU\}", [string]$Gpu)
    }
    $argumentLine = ($args | ForEach-Object {
        '"' + ([string]$_).Replace('"', '\"') + '"'
    }) -join " "

    $stdout = [string]$Job.Stdout
    $stderr = [string]$Job.Stderr
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $stdout) | Out-Null
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $stderr) | Out-Null

    $proc = Start-Process `
        -FilePath $Job.Python `
        -ArgumentList $argumentLine `
        -WorkingDirectory $Job.WorkDir `
        -RedirectStandardOutput $stdout `
        -RedirectStandardError $stderr `
        -PassThru `
        -WindowStyle Hidden

    $Job.Status = "running"
    $Job.Pid = $proc.Id
    $Job.Gpu = $Gpu
    $Job.StartedAt = (Get-Date).ToString("s")
    $Job.ResolvedArgs = $args
    return $proc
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

function Set-JobFinished {
    param(
        [pscustomobject]$Job,
        $ExitCode
    )

    $Job.ExitCode = $ExitCode
    $Job.EndedAt = (Get-Date).ToString("s")
    if (($null -ne $ExitCode -and [int]$ExitCode -eq 0) -or (Test-JobSuccessFromOutput -Job $Job)) {
        $Job.Status = "completed"
    } else {
        $Job.Status = "failed"
    }
}

$jobs = Get-Content -Path $QueuePath -Raw | ConvertFrom-Json
if ($jobs -isnot [array]) {
    $jobs = @($jobs)
}

$processes = @{}
Save-Status -Jobs $jobs

while ($true) {
    foreach ($job in $jobs) {
        if ($job.Status -eq "running") {
            $pidKey = [string]$job.Pid
            $proc = $processes[$pidKey]
            if ($null -eq $proc -and $job.Pid) {
                $proc = Get-Process -Id ([int]$job.Pid) -ErrorAction SilentlyContinue
                if ($null -ne $proc) {
                    $processes[$pidKey] = $proc
                } else {
                    if (Test-JobSuccessFromOutput -Job $job) {
                        Set-JobFinished -Job $job -ExitCode $null
                    } else {
                        $job.Status = "completed_unknown"
                        $job.EndedAt = (Get-Date).ToString("s")
                    }
                }
            }
            if ($null -ne $proc) {
                try {
                    if ($proc.HasExited) {
                        Set-JobFinished -Job $job -ExitCode $proc.ExitCode
                        $processes.Remove($pidKey)
                    }
                } catch {
                    if (Test-JobSuccessFromOutput -Job $job) {
                        Set-JobFinished -Job $job -ExitCode $null
                    } else {
                        $job.Status = "unknown"
                        $job.EndedAt = (Get-Date).ToString("s")
                    }
                    $processes.Remove($pidKey)
                }
            }
        }
    }

    $pending = @($jobs | Where-Object { $_.Status -eq "pending" })
    $running = @($jobs | Where-Object { $_.Status -eq "running" })
    if ($pending.Count -eq 0 -and $running.Count -eq 0) {
        Save-Status -Jobs $jobs
        break
    }

    $gpuStats = Get-GpuStats
    $runningCounts = Get-RunningCountByGpu -Jobs $jobs

    foreach ($job in $pending) {
        $running = @($jobs | Where-Object { $_.Status -eq "running" })
        if ($running.Count -ge $MaxTotal) {
            break
        }

        $selectedGpu = $null
        foreach ($gpu in $GpuIdArray) {
            $stat = $gpuStats[$gpu]
            if ($null -eq $stat) {
                continue
            }
            $busy = [math]::Max([double]$stat.Util, [double]$stat.MemoryPercent)
            if ($runningCounts[$gpu] -lt $MaxPerGpu -and $busy -lt $GpuBusyThreshold) {
                $selectedGpu = $gpu
                break
            }
        }

        if ($null -eq $selectedGpu) {
            break
        }

        $proc = Launch-Job -Job $job -Gpu $selectedGpu
        $processes[[string]$proc.Id] = $proc
        $runningCounts[$selectedGpu] += 1
        Save-Status -Jobs $jobs
        Start-Sleep -Seconds 5
        $gpuStats = Get-GpuStats
    }

    Save-Status -Jobs $jobs
    Start-Sleep -Seconds $PollSeconds
}
