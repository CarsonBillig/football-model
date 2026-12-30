@echo off
REM Game-day run, college basketball only: grade finished games, retrain, predict today's games, rebuild
REM docs\index.html and publish it. No prompts, so it can run on a schedule. run_weekly.bat also covers basketball.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run setup.bat first.
  exit /b 1
)
set PYTHONIOENCODING=utf-8
.venv\Scripts\python.exe update_model.py --cbb-only
if errorlevel 1 (
  echo The update failed - read the messages above.
  exit /b 1
)
git remote get-url origin >nul 2>&1
if errorlevel 1 exit /b 0
git add docs output/cbb cache/cbb
git commit -q -m "Basketball update %date% %time:~0,5%" -- docs output/cbb cache/cbb
git push -q
if errorlevel 1 (
  echo GitHub push failed - check your internet connection or GitHub sign-in.
  exit /b 1
)
echo Published.
