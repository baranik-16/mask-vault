$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

function Require-Command {
    param([Parameter(Mandatory = $true)][string]$Name)
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Required command '$Name' was not found in PATH."
    }
}

function Ensure-StorageEncryptionKey {
    param([Parameter(Mandatory = $true)][string]$BackendEnvPath)

    $content = Get-Content $BackendEnvPath -Raw
    $pattern = '(?m)^MASK_VAULT_STORAGE_ENCRYPTION_KEY=\s*$'
    if ($content -match $pattern) {
        $bytes = New-Object byte[] 32
        $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
        try {
            $rng.GetBytes($bytes)
        }
        finally {
            $rng.Dispose()
        }
        $key = [Convert]::ToBase64String($bytes)
        $content = [Regex]::Replace(
            $content,
            $pattern,
            "MASK_VAULT_STORAGE_ENCRYPTION_KEY=$key"
        )
        Set-Content -Path $BackendEnvPath -Value $content -NoNewline
        Write-Host "Generated a local AES-256 document-storage key in backend/.env."
    }
}

Require-Command "docker"
Require-Command "py"
Require-Command "node"
Require-Command "npm"

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
}
if (-not (Test-Path "backend/.env")) {
    Copy-Item "backend/.env.example" "backend/.env"
}
if (-not (Test-Path "frontend/.env.local")) {
    Copy-Item "frontend/.env.example" "frontend/.env.local"
}

Ensure-StorageEncryptionKey "backend/.env"

Write-Host "Starting PostgreSQL and Redis..."
docker compose up -d postgres redis

if (-not (Get-Command "uv" -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv into Python 3.12..."
    py -3.12 -m pip install uv
}

Write-Host "Installing backend dependencies..."
Push-Location "backend"
uv sync --group dev
Write-Host "Applying database migrations..."
uv run alembic upgrade head
Pop-Location

Write-Host "Installing frontend dependencies..."
Push-Location "frontend"
npm install
Pop-Location

Write-Host "Mask-Vault development environment is bootstrapped."
Write-Host "Run backend: cd backend; uv run fastapi dev src/mask_vault/main.py --host 127.0.0.1 --port 8000"
Write-Host "Run frontend: cd frontend; npm run dev"

Write-Host "For scanned documents, install local OCR once: powershell -ExecutionPolicy Bypass -File .\\scripts\\install-ocr.ps1"
