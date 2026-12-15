# Build DeerFinder.exe (a folder app: dist\DeerFinder\DeerFinder.exe plus its files).
# Run from the repo root:  powershell -ExecutionPolicy Bypass -File app\build_exe.ps1
# Needs the .venv-pre environment (torch with CUDA, timm, megadetector, onnx2torch for SpeciesNet) plus pyinstaller.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv-pre\Scripts\python.exe"
Set-Location $root

if (-not (Test-Path "app\models\calibration.json")) { & $py app\export_models.py }

& $py -m PyInstaller app\deer_app.py `
    --name DeerFinder --windowed --noconfirm --clean `
    --distpath app\dist --workpath app\build --specpath app\build `
    --add-data "$root\app\models;models" `
    --collect-all megadetector --collect-all yolov5 --collect-all torchvision --collect-all onnx2torch `
    --collect-submodules timm `
    --hidden-import deer_core --paths app `
    --exclude-module matplotlib.tests --exclude-module tensorboard --exclude-module wandb
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
Write-Host "Built app\dist\DeerFinder\DeerFinder.exe"
