@echo off
REM RAFIDAIN R7 - live demo: double-click a goal marker, then Ctrl+right-drag moves it, Ctrl+left-drag rotates it
REM add --xray to see the motors and electronics through the covers
cd /d "%~dp0"
".venv\Scripts\python.exe" scripts\demo_live.py --policy runs\final_policy.pt %*
if errorlevel 1 pause
