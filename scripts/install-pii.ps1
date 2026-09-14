$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location (Join-Path $ProjectRoot "backend")

function Assert-LastCommandSucceeded {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Step
    )

    if ($LASTEXITCODE -ne 0) {
        throw "$Step failed with exit code $LASTEXITCODE."
    }
}

if (-not (Get-Command "uv" -ErrorAction SilentlyContinue)) {
    throw "uv is required. Run scripts/bootstrap.ps1 first."
}

Write-Host "Synchronizing Mask-Vault backend dependencies..."
uv sync --group dev --group ocr --group pii
Assert-LastCommandSucceeded "Backend dependency synchronization"

Write-Host "Verifying local spaCy runtime and English model..."
uv run python -c "import spacy, en_core_web_sm; nlp = en_core_web_sm.load(); print('spaCy:', spacy.__version__); print('Model:', nlp.meta.get('name', 'en_core_web_sm'))"
Assert-LastCommandSucceeded "spaCy model verification"

Write-Host "Running the internal structured PII validation..."
uv run python -m mask_vault.diagnostics.pii_validation
Assert-LastCommandSucceeded "Structured PII validation"

Write-Host ""
Write-Host "Local structured PII detection is ready."