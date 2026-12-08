$ErrorActionPreference = "Stop"
$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $AppDir

if (Test-Path "$AppDir\.venv\Scripts\python.exe") {
    $Py = "$AppDir\.venv\Scripts\python.exe"
} elseif (Test-Path "$AppDir\..\plant-disease\.venv\Scripts\python.exe") {
    $Py = "$AppDir\..\plant-disease\.venv\Scripts\python.exe"
} else {
    $Py = "python"
}

& $Py -m streamlit run "$AppDir\app.py" --server.port 8502
