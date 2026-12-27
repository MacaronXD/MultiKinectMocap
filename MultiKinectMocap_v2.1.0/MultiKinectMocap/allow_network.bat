@echo off
cd /d "%~dp0"
net session >nul 2>nul
if "%errorlevel%"=="0" goto admin
echo  管理者として実行し直します。確認の画面が出たら「はい」を押してください。
powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
exit /b 0

:admin
title MultiKinectMocap ネットワークの許可
netsh advfirewall firewall delete rule name="MultiKinectMocap" >nul 2>nul
netsh advfirewall firewall add rule name="MultiKinectMocap" dir=in action=allow protocol=TCP localport=39601 profile=any >nul
if not "%errorlevel%"=="0" goto fail
netsh advfirewall firewall add rule name="MultiKinectMocap" dir=in action=allow protocol=UDP localport=39600 profile=any >nul
if not "%errorlevel%"=="0" goto fail
echo.
echo  WindowsファイアウォールでMultiKinectMocapの通信(TCP 39601 と UDP 39600)を許可しました。
echo  Wi-Fi、有線LAN、PC同士を直接つないだケーブルのどれでも使えます。
echo.
echo  元に戻すときは、管理者のコマンドプロンプトで次を実行してください:
echo  netsh advfirewall firewall delete rule name="MultiKinectMocap"
pause
exit /b 0

:fail
echo.
echo  設定できませんでした。
pause
exit /b 1
