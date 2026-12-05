@echo off
rem Double-click to pack the app's logs and settings into a zip on the desktop (to send when something doesn't work).
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher\diagnose.ps1"
