@echo off
cd /d C:\Users\admin\Trae\Didi
C:\Users\admin\Trae\Didi\.venv\Scripts\python.exe -u -m didi_taxi.server >> "%TEMP%\zc_didi.err.log" 2>&1
