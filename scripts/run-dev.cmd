@echo off
setlocal ENABLEDELAYEDEXPANSION

REM โฟลเดอร์โปรเจกต์
set "ROOT=%~dp0.."
pushd "%ROOT%"

REM Python ใน venv ถ้ามี
set "PY=%ROOT%\.venv312\Scripts\python.exe"
if exist "%PY%" (
  set "PYEXE=%PY%"
) else (
  set "PYEXE=python"
)

REM ===== Guardrails defaults =====
if not defined GR_USE         set "GR_USE=1"
if not defined GR_MIN_TOP1    set "GR_MIN_TOP1=0.80"
if not defined GR_MIN_SCORE   set "GR_MIN_SCORE=0.78"
if not defined GR_MIN_KW      set "GR_MIN_KW=0.02"
if not defined GR_MIN_OVERLAP set "GR_MIN_OVERLAP=0.15"
if not defined GR_MIN_LEN     set "GR_MIN_LEN=2"
if not defined GR_MIN_MARGIN  set "GR_MIN_MARGIN=0.02"

REM set "CSV_ENCODING=cp874"  REM เปิดถ้าต้องบังคับ encoding

set "PYTHONUTF8=1"

echo ==[ENV]====================
echo GR_USE=%GR_USE%
echo GR_MIN_TOP1=%GR_MIN_TOP1%
echo GR_MIN_SCORE=%GR_MIN_SCORE%
echo GR_MIN_KW=%GR_MIN_KW%
echo GR_MIN_OVERLAP=%GR_MIN_OVERLAP%
echo GR_MIN_LEN=%GR_MIN_LEN%
echo GR_MIN_MARGIN=%GR_MIN_MARGIN%
echo CSV_ENCODING=%CSV_ENCODING%
echo ===========================

REM Preflight
"%PYEXE%" "tools\preflight_check.py"
if errorlevel 1 (
  echo Preflight failed. กรุณาตรวจไฟล์และลองใหม่
  popd
  exit /b 1
)

popd
endlocal
