param(
    [string]$ModelDir = "artifacts_cn_3class",
    [string]$ModelName = "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    [switch]$SkipEnglishModel,
    [string]$EnModelDir = "artifacts_en_3class",
    [string]$EnModelName = "cardiffnlp/twitter-roberta-base-sentiment-latest",
    [string]$HfEndpoint = "https://hf-mirror.com",
    [string]$ApiHost = "127.0.0.1",
    [int]$Port = 8000,
    [switch]$SkipInstall,
    [switch]$UpgradePip,
    [switch]$NoAutoPrepareModel
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

function Get-PythonLauncher {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        return @("py", "-3")
    }

    if (Get-Command python -ErrorAction SilentlyContinue) {
        return @("python")
    }

    return $null
}

function Get-PythonCommandText([string[]]$launcher) {
    if ($launcher.Length -gt 1) {
        return "$($launcher[0]) $($launcher[1])"
    }
    return $launcher[0]
}

function Test-ValidModelDirectory([string]$dirPath) {
    if (-not (Test-Path $dirPath)) {
        return $false
    }

    $configFile = Join-Path $dirPath "config.json"
    if (-not (Test-Path $configFile)) {
        return $false
    }

    try {
        $config = Get-Content -Path $configFile -Raw | ConvertFrom-Json
    }
    catch {
        return $false
    }

    if (-not $config.model_type) {
        return $false
    }

    $weightFileA = Join-Path $dirPath "model.safetensors"
    $weightFileB = Join-Path $dirPath "pytorch_model.bin"
    return (Test-Path $weightFileA) -or (Test-Path $weightFileB)
}

function Ensure-ModelReady([string]$TargetDir, [string]$TargetModelName) {
    $ResolvedDir = Join-Path $ProjectRoot $TargetDir
    if (Test-ValidModelDirectory $ResolvedDir) {
        return
    }

    if ($NoAutoPrepareModel) {
        Write-Error "Model directory '$TargetDir' is missing or invalid. Prepare or train first."
        exit 1
    }

    $PrepareScript = Join-Path $ProjectRoot "prepare-model.ps1"
    if (-not (Test-Path $PrepareScript)) {
        Write-Error "prepare-model.ps1 not found: $PrepareScript"
        exit 1
    }

    Write-Host "Model directory '$TargetDir' missing or invalid. Auto-preparing model '$TargetModelName'..." -ForegroundColor Cyan
    & $PrepareScript -ModelDir $TargetDir -ModelName $TargetModelName -HfEndpoint $HfEndpoint
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Auto model preparation failed for '$TargetDir'."
        exit 1
    }

    if (-not (Test-ValidModelDirectory $ResolvedDir)) {
        Write-Error "Model directory '$TargetDir' is still invalid after preparation."
        exit 1
    }
}

$Launcher = Get-PythonLauncher
if ($null -eq $Launcher) {
    Write-Error "Python 3 not found. Please install Python first."
    exit 1
}

$PythonCmdText = Get-PythonCommandText $Launcher

if (-not $SkipInstall) {
    $InstallScript = Join-Path $ProjectRoot "install-deps.ps1"
    if (-not (Test-Path $InstallScript)) {
        Write-Error "install-deps.ps1 not found: $InstallScript"
        exit 1
    }

    Write-Host "Installing dependencies..." -ForegroundColor Cyan
    if ($UpgradePip) {
        & $InstallScript -UpgradePip
    } else {
        & $InstallScript
    }

    if ($LASTEXITCODE -ne 0) {
        Write-Error "Dependency installation failed."
        exit 1
    }
}

$ApiScript = Join-Path $ProjectRoot "src\api.py"
if (-not (Test-Path $ApiScript)) {
    Write-Error "API script not found: $ApiScript"
    exit 1
}

Ensure-ModelReady -TargetDir $ModelDir -TargetModelName $ModelName
if (-not $SkipEnglishModel) {
    Ensure-ModelReady -TargetDir $EnModelDir -TargetModelName $EnModelName
}

$ApiCommand = "$PythonCmdText src/api.py --model-dir `"$ModelDir`" --host $ApiHost --port $Port"
if (-not $SkipEnglishModel) {
    $ApiCommand = "$ApiCommand --en-model-dir `"$EnModelDir`""
}
Write-Host "Starting API service..." -ForegroundColor Cyan
Write-Host $ApiCommand -ForegroundColor DarkGray

$ApiProcess = Start-Process -FilePath "powershell" -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$ProjectRoot'; $ApiCommand"
) -PassThru

Start-Sleep -Seconds 2
$Url = "http://$ApiHost`:$Port/"
Write-Host "Opening browser: $Url" -ForegroundColor Cyan
Start-Process $Url | Out-Null

Write-Host "Done. API process ID: $($ApiProcess.Id)" -ForegroundColor Green
Write-Host "To stop service: Stop-Process -Id $($ApiProcess.Id)" -ForegroundColor Yellow
