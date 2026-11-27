@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python optimize_gourd.py
echo Open assets\calibration_latest.png to review fit.
pause