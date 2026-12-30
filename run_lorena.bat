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

"%PYTHON_EXE%" -m lorena %*
if errorlevel 1 (
    echo.
    echo [ERRO] L.O.R.E.N.A. encerrou com codigo %errorlevel%.
    pause
    exit /b %errorlevel%
)
