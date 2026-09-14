$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location (Join-Path $ProjectRoot "backend")

if (-not (Get-Command "uv" -ErrorAction SilentlyContinue)) {
    throw "uv is required. Run scripts/bootstrap.ps1 first."
}

Write-Host "Synchronizing Mask-Vault backend dependencies while preserving OCR..."
uv sync --group dev --group ocr
if ($LASTEXITCODE -ne 0) {
    throw "Backend dependency synchronization failed."
}

Write-Host "Preparing the local English spaCy model used by Presidio..."
uv run python -m spacy download en_core_web_sm
if ($LASTEXITCODE -ne 0) {
    throw "spaCy language-model installation failed."
}

Write-Host "Running the internal structured PII validation..."
uv run python -m mask_vault.diagnostics.pii_validation
if ($LASTEXITCODE -ne 0) {
    throw "Structured PII validation failed."
}

Write-Host ""
Write-Host "Local structured PII detection is ready."
