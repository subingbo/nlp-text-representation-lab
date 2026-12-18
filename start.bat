@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist "web\dist\index.html" (
  echo [Cijian] Frontend build not found. Building now, this may take a minute...
  pushd web
  call npm install --no-audit --no-fund
  call npm run build
  if errorlevel 1 (
    echo [Cijian] Build failed. Please run "npm install" and "npm run build" in web\ manually.
    popd
    pause
    exit /b 1
  )
  popd
)

python run.py
pause
