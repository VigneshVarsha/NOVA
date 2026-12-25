# One-click launcher for standalone NOVA PC 2.0 (NO Ollama daemon required!) + separate RAG Agent
Write-Host "Starting separate RAG Agent (port 8001) in background window ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location 'D:\ProgrammingCourse\RAG Agent'; & 'D:\ProgrammingCourse\RAG Agent\.venv\Scripts\python.exe' -m uvicorn app.server:app --host 127.0.0.1 --port 8001"
)

Start-Sleep -Seconds 2

Write-Host "Starting standalone NOVA PC 2.0 (port 8000, auto-loads Qwen3.5-4B GGUF) and opening browser ..." -ForegroundColor Cyan
Start-Process "http://127.0.0.1:8000"
Set-Location "D:\ProgrammingCourse\PROJECT_NOVA"
& "D:\ProgrammingCourse\PROJECT_NOVA\.venv\Scripts\python.exe" -m uvicorn runtime.web.server:app --host 127.0.0.1 --port 8000
