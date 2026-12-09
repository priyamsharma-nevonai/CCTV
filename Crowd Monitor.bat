@echo off
rem Starts the web interface and opens the Crowd Monitor page (http://127.0.0.1:8000/crowd).
rem If the app is already running, just open that address in the browser.
cd /d "%~dp0"
python web\people_counter_server.py --crowd
if errorlevel 1 start "" http://127.0.0.1:8000/crowd & pause
