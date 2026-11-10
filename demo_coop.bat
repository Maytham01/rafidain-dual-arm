@echo off
REM RAFIDAIN R7 - live cooperation scenarios (learned parameters)
cd /d "%~dp0"
echo.
echo   1 = Handover in the air        (one arm gives, the other takes and places)
echo   2 = Carrying a tray together   (both arms, kept level)
echo   3 = Hold and insert            (peg into a hole, 1.5 mm clearance)
echo.
set /p choice="Choose 1, 2 or 3: "
set task=handover
if "%choice%"=="2" set task=carry
if "%choice%"=="3" set task=insert
".venv\Scripts\python.exe" -m rafidain.coop.viz live --task %task% %*
if errorlevel 1 pause
