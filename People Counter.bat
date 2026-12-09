@echo off
rem Starts the People Counter web interface and opens it in the browser (http://127.0.0.1:8000).
rem Keep this window open while you use it; close it to stop.
cd /d "%~dp0"
python web\people_counter_server.py
if errorlevel 1 pause
