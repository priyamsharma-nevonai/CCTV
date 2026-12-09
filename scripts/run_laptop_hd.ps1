# Runs the app on the laptop webcam at full resolution (1280x720) for longer-distance
# face recognition. Starts the webcam relay, then the app; stops the relay when the app closes.
#   .\scripts\run_laptop_hd.ps1
#   .\scripts\run_laptop_hd.ps1 -Camera 1 -Width 1920 -Height 1080     # an external USB camera
param(
    [int]$Camera = 0,
    [int]$Width = 1280,
    [int]$Height = 720,
    [string]$Config = "config\laptop_hd.yaml"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$cam = Join-Path $root "build-mingw\cctv_cam.exe"
$app = Join-Path $root "build-mingw\cctv_edge.exe"
if (-not (Test-Path $cam) -or -not (Test-Path $app)) { throw "Build first: scripts\build_mingw.ps1" }

Get-Process cctv_cam -ErrorAction SilentlyContinue | Stop-Process -Force
$relay = Start-Process $cam -ArgumentList "$Camera", "--width", "$Width", "--height", "$Height" -PassThru -WindowStyle Hidden
try {
    Start-Sleep -Seconds 3
    if ($relay.HasExited) { throw "The webcam could not be opened (is another program using it?)" }
    Write-Host "Webcam relay running at ${Width}x${Height}. Starting the app (press q in the preview window to quit)..."
    & $app --config $Config
}
finally {
    if (-not $relay.HasExited) { Stop-Process -Id $relay.Id -Force }
}
