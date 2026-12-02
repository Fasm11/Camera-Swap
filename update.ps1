# Updates Face Swap Filter to the latest version on GitHub. Run via update.bat.
# Keeps your models, faces and settings. Only code and docs are replaced.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$zipUrl = "https://github.com/Fasm11/Camera-Swap/archive/refs/heads/main.zip"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Fail($msg) { Write-Host "`nERROR: $msg" -ForegroundColor Red; exit 1 }

$tmp = Join-Path $env:TEMP "face-swap-update"
if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
New-Item -ItemType Directory $tmp | Out-Null

Write-Host "Downloading latest version..."
try { Invoke-WebRequest -Uri $zipUrl -OutFile "$tmp\new.zip" -UseBasicParsing }
catch { Fail "Download failed. Check your internet connection. ($($_.Exception.Message))" }
Expand-Archive "$tmp\new.zip" -DestinationPath "$tmp\x"
$new = Get-ChildItem "$tmp\x" -Directory | Select-Object -First 1
if (-not $new -or -not (Test-Path "$($new.FullName)\app.py")) { Fail "The download did not contain app.py. Nothing was changed." }

$oldReq = if (Test-Path "$here\requirements.txt") { (Get-FileHash "$here\requirements.txt").Hash } else { "" }

# Copy top-level files only: models\, faces\, settings.json and run.bat are never in the zip, so they are never touched.
$changed = @()
foreach ($f in Get-ChildItem $new.FullName -File) {
    $dest = Join-Path $here $f.Name
    if (-not (Test-Path $dest) -or (Get-FileHash $dest).Hash -ne (Get-FileHash $f.FullName).Hash) {
        Copy-Item $f.FullName $dest -Force
        $changed += $f.Name
    }
}
Remove-Item $tmp -Recurse -Force

if ($changed.Count -eq 0) { Write-Host "`nAlready up to date." -ForegroundColor Green; exit 0 }
Write-Host "`nUpdated: $($changed -join ', ')" -ForegroundColor Green

# New packages needed? install.ps1 is safe to re-run and fast when everything is present.
if ((Get-FileHash "$here\requirements.txt").Hash -ne $oldReq) {
    Write-Host "`nNew requirements found: installing them..." -ForegroundColor Yellow
    & "$here\install.ps1"
}
Write-Host "`nDone. Start the app with run.bat." -ForegroundColor Green
