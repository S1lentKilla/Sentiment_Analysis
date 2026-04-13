param(
    [switch]$UpgradePip
)

$ErrorActionPreference = "Stop"

Write-Host "[1/4] Locating project root..." -ForegroundColor Cyan
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$RequirementsFile = Join-Path $ProjectRoot "requirements.txt"

if (-not (Test-Path $RequirementsFile)) {
    Write-Error "requirements.txt not found: $RequirementsFile"
    exit 1
}

function Get-PythonLauncher {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        return @("py", "-3")
    }

    if (Get-Command python -ErrorAction SilentlyContinue) {
        return @("python")
    }

    return $null
}

$Launcher = Get-PythonLauncher
if ($null -eq $Launcher) {
    Write-Error "Python was not found. Please install Python 3 first."
    exit 1
}

$PythonCmd = $Launcher[0]
$PythonArgs = @()
if ($Launcher.Length -gt 1) {
    $PythonArgs = $Launcher[1..($Launcher.Length - 1)]
}

Write-Host "[2/4] Checking Python version..." -ForegroundColor Cyan
& $PythonCmd @PythonArgs --version
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to run Python."
    exit 1
}

if ($UpgradePip) {
    Write-Host "[3/4] Upgrading pip..." -ForegroundColor Cyan
    & $PythonCmd @PythonArgs -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) {
        Write-Error "pip upgrade failed."
        exit 1
    }
}

Write-Host "[4/4] Installing dependencies from requirements.txt..." -ForegroundColor Cyan
& $PythonCmd @PythonArgs -m pip install -r $RequirementsFile
if ($LASTEXITCODE -ne 0) {
    Write-Error "Dependency installation failed."
    exit 1
}

Write-Host "Dependencies installed successfully." -ForegroundColor Green
