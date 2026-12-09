@echo off
rem Double-click: choose a video, watch the IN / OUT count, read the totals at the end.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\count_video.ps1"
echo.
pause
