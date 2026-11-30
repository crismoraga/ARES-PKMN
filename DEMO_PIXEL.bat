@echo off
rem ARES-U pixel-only live demo: same agent, same game, same seed; left = empty KB, right = KB from previous games.
rem The race result equals the recorded x2 experiment frame for frame (deterministic emulator + seed).
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
echo.
echo  1) Esmeralda  semilla 3   (vacia 32.368 vs cadena 10.698 fotogramas)  ~2 min
echo  2) Cristal    semilla 0
echo  3) HeartGold  semilla 7   (DS: corre una copia y luego la otra)
echo  4) Video de respaldo (Esmeralda s3, regenerado desde el registro de botones)
echo.
set /p OPT="Opcion: "
if "%OPT%"=="1" %PY% scripts\pixel_demo.py live --game emerald --seed 3 --speed 8
if "%OPT%"=="2" %PY% scripts\pixel_demo.py live --game cristal --seed 0 --speed 4
if "%OPT%"=="3" %PY% scripts\pixel_demo.py live --game heartgold --seed 7 --speed 8
if "%OPT%"=="4" start "" artifacts\pixel\demo_emerald_s3.mp4
