@echo off
REM RAFIDAIN R7 - live training window: 36 of the 1024 stations being trained right now + learning curves
REM (start the training first: scripts\train.py writes runs\<name>\live.bin)
cd /d "%~dp0"
".venv\Scripts\python.exe" scripts\watch_training.py --run runs\reach_v6 %*
if errorlevel 1 pause
