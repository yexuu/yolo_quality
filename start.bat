@echo off
chcp 65001 >nul
rem ============================================================
rem YOLO 数据集质量检测工具 · Windows 启动脚本
rem
rem 使用方法：
rem   双击 start.bat                 启动图形界面
rem   start.bat 数据集目录 [参数]    走命令行，参数与 cli.py 相同
rem   例：start.bat D:\data\ship --clean --clean-on scene_resplit
rem
rem 首次运行会自动创建 .venv 并安装 requirements.txt 中的依赖，
rem 需要本机已安装 Python 3.9+ 且已加入 PATH。
rem ============================================================
setlocal
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
set "DEPS_OK=.venv\.deps_ok"
if exist "%DEPS_OK%" goto run

where python >nul 2>nul
if errorlevel 1 goto no_python

echo [信息] 首次运行：创建虚拟环境并安装依赖，需要几分钟，请勿关闭窗口
if not exist "%PY%" python -m venv .venv
if errorlevel 1 goto setup_failed
"%PY%" -m pip install -r requirements.txt -i https://mirrors.cloud.tencent.com/pypi/simple/
if errorlevel 1 goto setup_failed
echo ok> "%DEPS_OK%"

:run
if "%~1"=="" goto gui
"%PY%" cli.py %*
exit /b %errorlevel%

:gui
"%PY%" main.py
if errorlevel 1 goto gui_failed
exit /b 0

:no_python
echo [错误] 未找到 Python。请安装 Python 3.9+，安装时勾选 Add to PATH
goto fail

:setup_failed
echo [错误] 环境准备失败，请根据上方输出排查后重新运行本脚本
goto fail

:gui_failed
echo [错误] 图形界面异常退出，请查看上方日志

:fail
echo.
pause
exit /b 1
