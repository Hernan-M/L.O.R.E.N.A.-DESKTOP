@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE=.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [ERRO] Ambiente virtual .venv nao encontrado e Python nao esta no PATH.
        pause
        exit /b 1
    )
    set "PYTHON_EXE=python"
)

if /i "%~1"=="--test" (
    "%PYTHON_EXE%" -m pytest -q
    goto :done
)

if /i "%~1"=="--debug" (
    "%PYTHON_EXE%" tools\debug_view.py
    goto :done
)

"%PYTHON_EXE%" -m lorena %*

:done
if errorlevel 1 (
    echo.
    echo [ERRO] Processo encerrou com codigo %errorlevel%.
    pause
    exit /b %errorlevel%
)
