# Downloads the face models from the official OpenCV Zoo into models/.
#   powershell -ExecutionPolicy Bypass -File scripts\download_face_models.ps1
#
#   YuNet  face_detection_yunet_2023mar.onnx    (MIT,        ~230 KB)
#   SFace  face_recognition_sface_2021dec.onnx  (Apache-2.0, ~37 MB)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$root = Split-Path -Parent $PSScriptRoot
$models = Join-Path $root "models"
New-Item -ItemType Directory -Force $models | Out-Null

$base = "https://github.com/opencv/opencv_zoo/raw/main/models"
$files = @(
    @{ Name = "face_detection_yunet_2023mar.onnx";   Url = "$base/face_detection_yunet/face_detection_yunet_2023mar.onnx";     MinBytes = 200KB },
    @{ Name = "face_recognition_sface_2021dec.onnx"; Url = "$base/face_recognition_sface/face_recognition_sface_2021dec.onnx"; MinBytes = 30MB }
)
foreach ($f in $files) {
    $dst = Join-Path $models $f.Name
    if ((Test-Path $dst) -and ((Get-Item $dst).Length -ge $f.MinBytes)) {
        Write-Host "$($f.Name) already present"
        continue
    }
    Write-Host "Downloading $($f.Name)..."
    Invoke-WebRequest $f.Url -OutFile $dst -UseBasicParsing
    if ((Get-Item $dst).Length -lt $f.MinBytes) { throw "$($f.Name) looks incomplete (got $((Get-Item $dst).Length) bytes)" }
}
Write-Host ""
Write-Host "Done. Face recognition is switched on in config\face.yaml."
