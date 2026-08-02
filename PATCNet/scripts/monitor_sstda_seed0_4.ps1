param(
    [Parameter(Mandatory = $true)]
    [string]$LogRoot,
    [int]$IntervalSeconds = 30
)

$ErrorActionPreference = "Stop"
$ManifestPath = Join-Path $LogRoot "manifest.csv"
if (-not (Test-Path $ManifestPath)) {
    throw "Manifest not found: $ManifestPath"
}

while ($true) {
    Clear-Host
    Write-Host "Time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    Write-Host "LogRoot: $LogRoot"
    Write-Host ""

    Write-Host "GPU:"
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
    Write-Host ""

    Write-Host "Processes:"
    Import-Csv $ManifestPath | ForEach-Object {
        $proc = Get-Process -Id ([int]$_.pid) -ErrorAction SilentlyContinue
        [PSCustomObject]@{
            pid = $_.pid
            dataset = $_.dataset
            seed = $_.seed
            gpu = $_.gpu_id
            status = if ($proc) { "running" } else { "exited" }
            cpu = if ($proc) { "{0:N1}" -f $proc.CPU } else { "" }
        }
    } | Format-Table -AutoSize

    Write-Host ""
    Write-Host "Recent stderr:"
    Get-ChildItem -Path $LogRoot -Filter "*.err.log" | Sort-Object Name | ForEach-Object {
        Write-Host ""
        Write-Host "### $($_.Name)"
        Get-Content -Path $_.FullName -Tail 8
    }

    Write-Host ""
    Write-Host "Recent training logs:"
    Get-ChildItem -Path (Join-Path (Split-Path $LogRoot -Parent) "..\SSTDA") -Recurse -Filter "log.txt" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 10 |
        ForEach-Object {
            Write-Host ""
            Write-Host "### $($_.FullName)"
            Get-Content -Path $_.FullName -Tail 8
        }

    Start-Sleep -Seconds $IntervalSeconds
}
