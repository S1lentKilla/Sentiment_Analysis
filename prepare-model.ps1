param(
    [string]$ModelDir = "artifacts_cn_3class",
    [string]$ModelName = "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    [string]$HfEndpoint = "https://hf-mirror.com"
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

$Launcher = Get-PythonLauncher
if ($null -eq $Launcher) {
    Write-Error "Python 3 not found. Please install Python first."
    exit 1
}

$PythonCmd = $Launcher[0]
$PythonArgs = @()
if ($Launcher.Length -gt 1) {
    $PythonArgs = $Launcher[1..($Launcher.Length - 1)]
}

$ResolvedModelDir = Join-Path $ProjectRoot $ModelDir
New-Item -ItemType Directory -Path $ResolvedModelDir -Force | Out-Null

$TempScript = Join-Path $env:TEMP ("prepare_model_" + [guid]::NewGuid().ToString() + ".py")
$PyCode = @'
import argparse
import json
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer


parser = argparse.ArgumentParser()
parser.add_argument("--model-name", required=True)
parser.add_argument("--output-dir", required=True)
args = parser.parse_args()

output_dir = Path(args.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)

model = AutoModelForSequenceClassification.from_pretrained(args.model_name)
tokenizer = AutoTokenizer.from_pretrained(args.model_name)
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

id2label = model.config.id2label or {}
if id2label:
    norm_id2label = {str(int(k)): str(v) for k, v in id2label.items()}
else:
    norm_id2label = {str(i): f"label_{i}" for i in range(model.config.num_labels)}

label2id = {v: int(k) for k, v in norm_id2label.items()}

with open(output_dir / "id2label.json", "w", encoding="utf-8") as f:
    json.dump(norm_id2label, f, ensure_ascii=False, indent=2)

with open(output_dir / "label2id.json", "w", encoding="utf-8") as f:
    json.dump(label2id, f, ensure_ascii=False, indent=2)

print(f"Prepared model '{args.model_name}' in {output_dir}")
'@

Set-Content -Path $TempScript -Value $PyCode -Encoding UTF8

try {
    $env:HF_ENDPOINT = $HfEndpoint
    $env:HUGGINGFACE_HUB_ENDPOINT = $HfEndpoint

    Write-Host "Using model endpoint: $HfEndpoint" -ForegroundColor Cyan
    Write-Host "Preparing model: $ModelName" -ForegroundColor Cyan
    & $PythonCmd @PythonArgs $TempScript --model-name $ModelName --output-dir $ResolvedModelDir
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Model preparation failed."
        exit 1
    }

    Write-Host "Model prepared successfully at: $ResolvedModelDir" -ForegroundColor Green
}
finally {
    if (Test-Path $TempScript) {
        Remove-Item $TempScript -Force
    }
}
