# One-time setup for Face Swap Filter. Run via install.bat.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$venv = Join-Path $env:LOCALAPPDATA "face-swap-filter-venv"  # short path: onnxruntime DLLs fail on long ones

function Fail($msg) { Write-Host "`nERROR: $msg" -ForegroundColor Red; exit 1 }

# 1. Python 3.12
$py = $null
foreach ($c in @("py -3.12", "python")) {
    try {
        $v = & cmd /c "$c --version 2>&1"
        if ($v -match "Python 3\.(1[0-3])") { $py = $c; break }
    } catch {}
}
if (-not $py) { Fail "Python 3.10-3.13 not found. Install Python 3.12 from python.org (tick 'Add python.exe to PATH'), then run install.bat again." }
Write-Host "Using $py"

# 2. OBS (provides the Virtual Camera driver)
$obs = (Test-Path "$env:ProgramFiles\obs-studio") -or (Test-Path "${env:ProgramFiles(x86)}\obs-studio")
if (-not $obs) { Write-Host "Note: OBS Studio not found. That is fine: share the app's Output window in Discord. Install OBS later only if you want a real camera in Discord." }

# 3. Virtual environment and packages
if (-not (Test-Path "$venv\Scripts\python.exe")) { & cmd /c "$py -m venv `"$venv`"" }
$vpy = "$venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip
& $vpy -m pip install -r "$here\requirements.txt"

# insightface pulls CPU onnxruntime; swap it for the right build
& $vpy -m pip uninstall -y onnxruntime onnxruntime-gpu
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Host "NVIDIA GPU found: installing GPU runtime"
    & $vpy -m pip install "onnxruntime-gpu[cuda,cudnn]"
} else {
    Write-Host "No NVIDIA GPU found: installing CPU runtime (slow, expect a few fps)" -ForegroundColor Yellow
    & $vpy -m pip install onnxruntime
}

# 4. Model file (not bundled)
if (-not (Test-Path "$here\models\inswapper_128.onnx")) {
    Write-Host "`nWARNING: models\inswapper_128.onnx is missing. Put the file you were sent into the models folder." -ForegroundColor Yellow
}

# 5. Launcher
Set-Content -Path "$here\run.bat" -Value "@echo off`r`ncd /d `"%~dp0`"`r`n`"$vpy`" app.py`r`npause"
Write-Host "`nDone. Put photos in faces\<name>\ and double-click run.bat." -ForegroundColor Green
