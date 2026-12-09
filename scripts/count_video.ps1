# People IN / OUT counter for a video file.
# Opens a file picker, plays the chosen video once in the preview window with the running
# IN / OUT count at the top right, and prints the totals at the end.
#   .\scripts\count_video.ps1                      # choose the video in a dialog
#   .\scripts\count_video.ps1 -Video C:\clips\gate.mp4
# The counting line and its IN direction are set in config\video.yaml.
param(
    [string]$Video = "",
    [string]$Config = "config\video.yaml"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$app = Join-Path $root "build-mingw\cctv_edge.exe"
if (-not (Test-Path $app)) { throw "Build first: scripts\build_mingw.ps1" }

if (-not $Video) {
    Add-Type -AssemblyName System.Windows.Forms
    $dlg = New-Object System.Windows.Forms.OpenFileDialog
    $dlg.Title = "Choose the video to count people in"
    $dlg.Filter = "Video files|*.mp4;*.avi;*.mkv;*.mov;*.wmv;*.m4v;*.webm|All files|*.*"
    if ($dlg.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) { Write-Host "No video chosen."; return }
    $Video = $dlg.FileName
}
if (-not (Test-Path -LiteralPath $Video)) { throw "Video not found: $Video" }

Write-Host "Counting people in: $Video"
Write-Host "(press q in the preview window to close it)"
& $app --config $Config --video $Video
