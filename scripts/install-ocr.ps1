$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location (Join-Path $ProjectRoot "backend")

if (-not (Get-Command "uv" -ErrorAction SilentlyContinue)) {
    throw "uv is required. Run scripts/bootstrap.ps1 first."
}

Write-Host "Installing local PaddleOCR runtime (CPU)..."
uv sync --group dev --group ocr
if ($LASTEXITCODE -ne 0) {
    throw "OCR dependency installation failed."
}

Write-Host "Verifying PaddlePaddle..."
uv run python -c "import paddle; print('PaddlePaddle', paddle.__version__)"
if ($LASTEXITCODE -ne 0) {
    throw "PaddlePaddle verification failed."
}

Write-Host "Preparing OCR models and running the internal smoke validation..."
uv run python -m mask_vault.diagnostics.ocr_validation
if ($LASTEXITCODE -ne 0) {
    throw "OCR validation failed."
}

Write-Host ""
Write-Host "Local OCR runtime is ready."
