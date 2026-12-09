@echo off
rem Starts the web interface and opens the Plate Reader page (http://127.0.0.1:8000/plates).
rem If the People Counter is already running, just open that address in the browser.
cd /d "%~dp0"
python web\people_counter_server.py --plates
if errorlevel 1 start "" http://127.0.0.1:8000/plates & pause
