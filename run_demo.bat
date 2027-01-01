@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\installed.txt" (
    echo First run: installing the packages. This takes a few minutes.
    if not exist ".venv\Scripts\python.exe" py -3 -m venv .venv
    if not exist ".venv\Scripts\python.exe" python -m venv .venv
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
    echo ok> ".venv\installed.txt"
)

rem The store needs fastapi and uvicorn. Older installs may not have them.
".venv\Scripts\python.exe" -c "import fastapi, uvicorn" 2>nul
if errorlevel 1 ".venv\Scripts\python.exe" -m pip install fastapi uvicorn
if errorlevel 1 goto failed

if exist "artifacts\groups.csv" goto update

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo Notepad is opening. Paste your DagsHub token after DAGSHUB_TOKEN= then save and close it.
    notepad ".env"
)
echo Downloading the trained weights from DagsHub...
".venv\Scripts\python.exe" src\download_weights.py
if errorlevel 1 goto failed
goto start

:update
echo Checking DagsHub for newer weights...
".venv\Scripts\python.exe" src\download_weights.py
if errorlevel 1 echo Could not check, so the demo uses the weights already on this computer.

:start
".venv\Scripts\python.exe" app\server.py
if errorlevel 1 goto failed
goto end

:failed
echo.
echo Something went wrong. The message above says what.
pause

:end
