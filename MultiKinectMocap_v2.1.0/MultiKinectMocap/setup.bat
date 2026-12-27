@echo off
setlocal
cd /d "%~dp0"
title MultiKinectMocap セットアップ
echo.
echo  MultiKinectMocap のセットアップを始めます。
echo  ダウンロードがあるため、数分かかります。
echo  新しいPythonを入れたあとに実行すると、そのPythonに切り替えます。
echo.
rem --- セットアップ用に、どれか1つPythonを見つける(実行環境そのものは setup_helper.py が選ぶ) ---
set "PYH="
py -3 -c "import sys" >nul 2>nul
if "%errorlevel%"=="0" set "PYH=py -3"
if defined PYH goto run
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>nul
if "%errorlevel%"=="0" set "PYH=python"
if defined PYH goto run
for /d %%d in ("%LocalAppData%\Programs\Python\Python3*") do if exist "%%~d\python.exe" set "PYH="%%~d\python.exe""
if defined PYH goto run

rem --- Pythonがない: 最新版を入れる ---
echo  Python が見つかりません。
where winget >nul 2>nul
if not "%errorlevel%"=="0" goto nopy
set "NEWEST="
for /f "usebackq delims=" %%v in (`powershell -NoProfile -Command "$m = (winget search --id Python.Python.3 --source winget --accept-source-agreements | Out-String | Select-String -Pattern 'Python\.Python\.3\.(\d+)' -AllMatches).Matches; ($m | ForEach-Object { [int]$_.Groups[1].Value } | Sort-Object -Descending | Select-Object -First 1)"`) do set "NEWEST=3.%%v"
if not defined NEWEST set "NEWEST=3.14"
choice /c YN /m "Python %NEWEST% をインストールしますか"
if errorlevel 2 goto nopy
winget install -e --id Python.Python.%NEWEST% --accept-package-agreements --accept-source-agreements
py -3 -c "import sys" >nul 2>nul
if "%errorlevel%"=="0" set "PYH=py -3"
if defined PYH goto run
for /d %%d in ("%LocalAppData%\Programs\Python\Python3*") do if exist "%%~d\python.exe" set "PYH="%%~d\python.exe""
if defined PYH goto run
echo  インストールが終わったら、setup.bat をもう一度実行してください。
pause
exit /b 1

:run
%PYH% setup_helper.py
if not "%errorlevel%"=="0" goto fail
if not exist ".venv\Scripts\python.exe" goto fail
if exist "%SystemRoot%\System32\drivers\UsbDk.sys" goto done
echo.
echo  Kinectを複数台使うために、USBドライバー UsbDk が必要です。
echo  開いたページから UsbDk の x64.msi (最新版) を入手してインストールし、
echo  そのあとPCを再起動してください。
start "" "https://github.com/daynix/UsbDk/releases"
:done
echo.
echo  セットアップが終わりました。run.bat で起動します。
echo  Kinectなしで試すには run_demo.bat を使ってください。
pause
exit /b 0
:nopy
echo.
echo  python.org から最新の Python (64-bit) をインストールし、setup.bat をもう一度実行してください。
start "" "https://www.python.org/downloads/windows/"
pause
exit /b 1
:fail
echo.
echo  セットアップに失敗しました。上に表示されたメッセージを確認してください。
echo  ライブラリを読み込めない場合は、次の Visual C++ ランタイムを入れてから、もう一度実行してください。
echo  https://aka.ms/vs/17/release/vc_redist.x64.exe
echo  詳しい記録: data\setup_log.txt
pause
exit /b 1
