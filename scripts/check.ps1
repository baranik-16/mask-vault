$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

function Assert-LastCommandSucceeded {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Step
    )

    if ($LASTEXITCODE -ne 0) {
        throw "$Step failed with exit code $LASTEXITCODE."
    }
}

Write-Host "Checking backend..."
Push-Location "backend"

try {
    uv run ruff check .
    Assert-LastCommandSucceeded "Ruff"

    uv run mypy src
    Assert-LastCommandSucceeded "mypy"

    uv run pytest
    Assert-LastCommandSucceeded "pytest"

    uv run alembic check
    Assert-LastCommandSucceeded "Alembic schema check"

    uv run python -m mask_vault.diagnostics.extraction_validation
    Assert-LastCommandSucceeded "Extraction validation"
}
finally {
    Pop-Location
}

Write-Host "Checking frontend..."
Push-Location "frontend"

try {
    npm run lint
    Assert-LastCommandSucceeded "Frontend lint"

    npm run typecheck
    Assert-LastCommandSucceeded "Frontend typecheck"

    npm run build
    Assert-LastCommandSucceeded "Frontend production build"
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "All Mask-Vault quality checks passed."
