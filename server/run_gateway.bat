@echo off
cd /d C:\Users\admin\Trae\ZC_TQD_AI\server
C:\Python314\python.exe -u -m uvicorn app:app --host 0.0.0.0 --port 8000 >> "%TEMP%\zc_gw.err.log" 2>&1
