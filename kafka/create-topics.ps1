$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CreateTopicsSh = Join-Path $ScriptDir "create-topics.sh"

Write-Host "Running create-topics.sh inside absa-kafka..."
Get-Content $CreateTopicsSh -Raw | docker exec -i absa-kafka bash -c "tr -d '\r' | bash"
if ($LASTEXITCODE -ne 0) {
    throw "Topic creation failed with exit code $LASTEXITCODE"
}
