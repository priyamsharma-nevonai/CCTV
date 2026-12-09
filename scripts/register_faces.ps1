# Register several people one after another from a camera, then start the app.
#   powershell -ExecutionPolicy Bypass -File scripts\register_faces.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\register_faces.ps1 -Source http://192.168.1.34:8080/video
#   powershell -ExecutionPolicy Bypass -File scripts\register_faces.ps1 -NoRun     # only register
param(
    [string]$Source = "0",                    # 0 = laptop webcam, or a camera URL
    [string]$Config = "config\laptop.yaml",   # app config to start afterwards
    [int]$Photos = 6,
    [switch]$NoRun
)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$bin = @("build-mingw", "build\Release") | Where-Object { Test-Path (Join-Path $_ "cctv_face.exe") } | Select-Object -First 1
if (-not $bin) { Write-Host "cctv_face.exe not found - build the project first."; exit 1 }

# Only one program can use the webcam: close the app if it is open.
Get-Process cctv_edge -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 1

Write-Host "Registered now:"
& "$bin\cctv_face.exe" list | Where-Object { $_ -match "photo\(s\)|empty" } | ForEach-Object { Write-Host "  $_" }

while ($true) {
    Write-Host ""
    $name = (Read-Host "Name of the next person (just press Enter to finish)").Trim()
    if (-not $name) { break }
    Read-Host "Ask $name to look at the camera, then press Enter" | Out-Null
    & "$bin\cctv_face.exe" enroll $name $Source --count $Photos
    if ($LASTEXITCODE -ne 0) { Write-Host "$name was NOT registered - try again." }
}

Write-Host ""
Write-Host "Registered people:"
& "$bin\cctv_face.exe" list | Where-Object { $_ -match "photo\(s\)|empty" } | ForEach-Object { Write-Host "  $_" }

if (-not $NoRun) {
    Write-Host ""
    Write-Host "Starting the app (press q or Esc in the preview window to stop)..."
    & "$bin\cctv_edge.exe" --config $Config
}
