[CmdletBinding()]
param(
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
Set-Location $Root

function Write-Step([string]$Message) {
    Write-Host "`n=== $Message ===" -ForegroundColor Cyan
}

function Invoke-DockerChecked {
    param([string[]]$DockerArgs, [switch]$AllowFailure)
    $output = & docker @DockerArgs 2>&1
    $code = $LASTEXITCODE
    if ($output) { $output | ForEach-Object { Write-Host $_ } }
    if ($code -ne 0 -and -not $AllowFailure) {
        throw "Docker command failed (exit $code): docker $($DockerArgs -join ' ')"
    }
    return ,$output
}

Write-Host "ABSA pipeline reset" -ForegroundColor Yellow
Write-Host "Project: $Root"
Write-Host "This will DELETE runtime data in PostgreSQL, the Elasticsearch index contents, Kafka topics, crawler state, Spark checkpoints, and dashboard runtime JSONL files."
Write-Host "Docker containers and volumes, models, training datasets, labels, and source code will be kept."

if (-not $Force) {
    $answer = Read-Host "Type RESET to continue"
    if ($answer -cne 'RESET') {
        Write-Host 'Cancelled. No changes were made.' -ForegroundColor Yellow
        exit 0
    }
}

Write-Step '1. Stop project Crawler, Spark, and Storage Python processes'
$patterns = @(
    'youtube_stream_crawler\.py',
    'spark_streaming_absa\.py',
    'storage_consumer\.py'
)
$targets = Get-CimInstance Win32_Process | Where-Object {
    $commandLine = $_.CommandLine
    $isProjectWorker = $false
    foreach ($pattern in $patterns) {
        if ($commandLine -match $pattern) { $isProjectWorker = $true; break }
    }
    ($_.Name -match '^python(w)?\.exe$') -and $isProjectWorker
}
# Stop child processes first, then parent processes. Do not stop AI Service or Dashboard Backend.
$targets = $targets | Sort-Object @{ Expression = { $_.ParentProcessId -eq 0 } }, ProcessId
foreach ($target in $targets) {
    try {
        Write-Host "Stopping PID $($target.ProcessId): $($target.CommandLine)"
        Stop-Process -Id $target.ProcessId -Force -ErrorAction Stop
    } catch {
        Write-Warning "Could not stop PID $($target.ProcessId): $_"
    }
}
Start-Sleep -Seconds 2

Write-Step '2. Verify Docker containers'
$containerNames = @('absa-postgres', 'absa-kafka')
foreach ($name in $containerNames) {
    $running = & docker inspect -f '{{.State.Running}}' $name 2>$null
    if ($LASTEXITCODE -ne 0 -or "$running".Trim() -ne 'true') {
        throw "Container '$name' is not running. Start Docker Compose first; no database/Kafka reset was performed after this check."
    }
}

Write-Step '3. Reset PostgreSQL tables'
Invoke-DockerChecked -DockerArgs @(
    'exec', 'absa-postgres', 'psql', '-v', 'ON_ERROR_STOP=1',
    '-U', 'absa', '-d', 'absa_gameshow', '-c',
    'TRUNCATE TABLE absa_aspects, enriched_comments RESTART IDENTITY;'
) | Out-Null

Write-Step '4. Delete documents from Elasticsearch'
try {
    $null = Invoke-RestMethod -Method POST `
        -Uri 'http://127.0.0.1:9200/absa-enriched-comments/_delete_by_query?refresh=true&conflicts=proceed' `
        -ContentType 'application/json' `
        -Body '{"query":{"match_all":{}}}'
    Write-Host 'Elasticsearch documents deleted.' -ForegroundColor Green
} catch {
    throw "Elasticsearch reset failed: $_"
}

Write-Step '5. Delete Kafka consumer group (if present)'
$groupOutput = Invoke-DockerChecked -DockerArgs @(
    'exec', 'absa-kafka', 'kafka-consumer-groups',
    '--bootstrap-server', 'kafka:29092', '--delete', '--group', 'absa-result-group'
) -AllowFailure
if ($LASTEXITCODE -ne 0) {
    Write-Warning 'Consumer group deletion returned a non-zero status. It may not exist; check that no consumer is active.'
}

Write-Step '6. Delete and recreate Kafka topics'
foreach ($topic in @('raw-comment', 'enriched-comment')) {
    Invoke-DockerChecked -DockerArgs @(
        'exec', 'absa-kafka', 'kafka-topics', '--bootstrap-server', 'kafka:29092',
        '--delete', '--topic', $topic
    ) -AllowFailure | Out-Null
}

$deadline = (Get-Date).AddSeconds(30)
do {
    $listed = & docker exec absa-kafka kafka-topics --bootstrap-server kafka:29092 --list 2>$null
    if ($LASTEXITCODE -ne 0) { throw 'Could not list Kafka topics while waiting for deletion.' }
    $remaining = @($listed | Where-Object { $_ -in @('raw-comment', 'enriched-comment') })
    if ($remaining.Count -eq 0) { break }
    Start-Sleep -Seconds 2
} while ((Get-Date) -lt $deadline)
if ($remaining.Count -gt 0) {
    throw "Kafka topics were not fully deleted within 30 seconds: $($remaining -join ', ')"
}

foreach ($topic in @('raw-comment', 'enriched-comment')) {
    Invoke-DockerChecked -DockerArgs @(
        'exec', 'absa-kafka', 'kafka-topics', '--bootstrap-server', 'kafka:29092',
        '--create', '--if-not-exists', '--topic', $topic,
        '--partitions', '1', '--replication-factor', '1'
    ) | Out-Null
}

Write-Step '7. Remove Crawler state, Spark checkpoints, and runtime dedup/output files'
$paths = @(
    'state\dashboard_crawler_state.json',
    'state\manual_100_state.json',
    'state\manual_test_state.json',
    'state\youtube_500_test.json',
    'state\spark_checkpoints\dashboard_live',
    'state\spark_checkpoints\manual_100',
    'state\spark_checkpoints\youtube_510_test',
    'data\cleaned\dashboard_live.jsonl',
    'data\cleaned\dashboard_live.confirmed.jsonl',
    'data\cleaned\dashboard_live.failed.jsonl',
    'data\cleaned\manual_100.jsonl',
    'data\cleaned\youtube_510_test.jsonl'
)
foreach ($relative in $paths) {
    $full = Join-Path $Root $relative
    if (Test-Path -LiteralPath $full) {
        Remove-Item -LiteralPath $full -Recurse -Force
        Write-Host "Removed $relative"
    }
}

Write-Step '8. Clear runtime logs for a clean next run'
$logs = @(
    'logs\dashboard_crawler_internal.log',
    'logs\dashboard_spark.log',
    'logs\dashboard_storage.log',
    'logs\manual_100_crawler.log',
    'logs\manual_test_crawler.log'
)
foreach ($relative in $logs) {
    $full = Join-Path $Root $relative
    if (Test-Path -LiteralPath $full) { Clear-Content -LiteralPath $full }
}

Write-Step '9. Verify reset'
$pg = & docker exec absa-postgres psql -U absa -d absa_gameshow -At -c `
    'SELECT (SELECT COUNT(*) FROM enriched_comments), (SELECT COUNT(*) FROM absa_aspects);'
if ($LASTEXITCODE -ne 0) { throw 'Could not verify PostgreSQL reset.' }
Write-Host "PostgreSQL counts (enriched_comments, absa_aspects): $pg"

$es = Invoke-RestMethod -Uri 'http://127.0.0.1:9200/absa-enriched-comments/_count'
Write-Host "Elasticsearch document count: $($es.count)"

$offsets = Invoke-DockerChecked -DockerArgs @(
    'exec', 'absa-kafka', 'kafka-get-offsets', '--bootstrap-server', 'kafka:29092',
    '--topic', 'raw-comment', '--topic', 'enriched-comment'
)
Write-Host 'Kafka offsets:'
$offsets | ForEach-Object { Write-Host $_ }

$checkPaths = @(
    'state\dashboard_crawler_state.json',
    'state\spark_checkpoints\dashboard_live',
    'data\cleaned\dashboard_live.jsonl',
    'data\cleaned\dashboard_live.confirmed.jsonl',
    'data\cleaned\dashboard_live.failed.jsonl'
)
foreach ($relative in $checkPaths) {
    $exists = Test-Path -LiteralPath (Join-Path $Root $relative)
    Write-Host ("{0}: {1}" -f $relative, $exists)
}

Write-Host "`nRESET FINISHED. Docker containers remain running. Start Storage, then Spark, then Crawler when ready." -ForegroundColor Green
