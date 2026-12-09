@echo off
rem Starts the web interface so it can ALSO be opened from a phone on the same Wi-Fi.
rem The window shows the link (with an access key) to open on the phone.
cd /d "%~dp0"
python web\people_counter_server.py --lan
if errorlevel 1 pause
