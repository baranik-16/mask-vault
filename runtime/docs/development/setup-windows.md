# Windows Development Setup

## Prerequisites

Install Python 3.12, Node.js LTS, Docker Desktop, Git, VS Code, and Windows Terminal.

## First bootstrap

Run in **PowerShell from the project root**:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1
```

The script creates local environment files when missing, generates a random AES-256 storage key in `backend/.env`, starts PostgreSQL/Redis, installs dependencies, and applies Alembic migrations.

## Start backend

Run in **PowerShell from `backend`**:

```powershell
uv run fastapi dev src/mask_vault/main.py --host 127.0.0.1 --port 8000
```

## Start frontend

Run in **PowerShell from `frontend`**:

```powershell
npm run dev
```

Open `http://localhost:3000`.

## Quality checks

Run in **PowerShell from the project root**:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\check.ps1
```

## Security note

Authentication is a later hardening step. Keep this build bound to localhost/private development infrastructure and do not expose it directly to the public internet.
