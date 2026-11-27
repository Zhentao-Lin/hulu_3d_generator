@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    echo 已存在 .venv，将在此基础上更新依赖...
) else (
    echo 正在创建虚拟环境 .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo 创建失败。请确认已安装 Python 3.9+ 且已加入 PATH。
        pause
        exit /b 1
    )
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
    echo 依赖安装失败。
    pause
    exit /b 1
)

echo.
echo 完成。请双击 run.bat 启动程序。
pause