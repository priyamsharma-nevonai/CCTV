@echo off
rem Weapon test from a PHONE on the same Wi-Fi: this window shows the link to open on the phone.
rem On the phone tap 'Record with phone camera', record, and the clip is checked for weapons.
rem Keep this window open while testing; close it to stop.
cd /d "%~dp0"
python web\people_counter_server.py --lan --weapons
if errorlevel 1 pause
