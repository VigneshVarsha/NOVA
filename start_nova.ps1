# One-click launcher for NOVA PC 2.0 + Local RAG Agent
Write-Host "Checking local Ollama at http://127.0.0.1:11434 ..." -ForegroundColor Cyan
try {
    $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2
    Write-Host "  Ollama is running!" -ForegroundColor Green
} catch {
    Write-Host "  WARNING: Ollama is not reachable on port 11434. Start Ollama Desktop or run 'ollama serve'." -ForegroundColor Yellow
}

Write-Host "Starting RAG Agent (port 8001) in background window ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location 'D:\ProgrammingCourse\RAG Agent'; & 'D:\ProgrammingCourse\RAG Agent\.venv\Scripts\python.exe' -m uvicorn app.server:app --host 127.0.0.1 --port 8001"
)

Start-Sleep -Seconds 2

Write-Host "Starting NOVA PC 2.0 (port 8000) and opening browser ..." -ForegroundColor Cyan
Start-Process "http://127.0.0.1:8000"
Set-Location "D:\ProgrammingCourse\PROJECT_NOVA"
& "D:\ProgrammingCourse\PROJECT_NOVA\.venv\Scripts\python.exe" -m uvicorn runtime.web.server:app --host 127.0.0.1 --port 8000
