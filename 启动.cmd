@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [错误] 没有找到 .venv，请先执行：
  echo    python -m venv .venv
  echo    .venv\Scripts\pip install -e ".[dev]"
  pause
  exit /b 1
)

echo 正在启动 Pocket-Claw...
echo.
".venv\Scripts\python.exe" -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8010

echo.
echo 服务已停止。
pause
