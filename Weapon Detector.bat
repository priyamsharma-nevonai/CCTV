@echo off
rem Starts the web interface and opens the Weapon Detector page (http://127.0.0.1:8000/weapons).
rem If the app is already running, just open that address in the browser.
cd /d "%~dp0"
python web\people_counter_server.py --weapons
if errorlevel 1 start "" http://127.0.0.1:8000/weapons & pause
