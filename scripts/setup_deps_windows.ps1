# Downloads prebuilt OpenCV and ONNX Runtime (GPU) for Windows x64 into third_party/.
#   powershell -ExecutionPolicy Bypass -File scripts\setup_deps_windows.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\setup_deps_windows.ps1 -OrtVersion 1.32.0 -OpenCvVersion 4.14.0
#
# ONNX Runtime comes from Microsoft's official NuGet feed (Microsoft.ML.OnnxRuntime.Gpu.Windows,
# includes CUDA + TensorRT providers); OpenCV from the official GitHub release.
param(
    [string]$OrtVersion = "1.32.0",
    [string]$OpenCvVersion = "4.14.0",
    [switch]$CpuOnly          # Microsoft.ML.OnnxRuntime (CPU) instead of the GPU package
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # makes Invoke-WebRequest much faster
$root = Split-Path -Parent $PSScriptRoot
$tp = Join-Path $root "third_party"
$dl = Join-Path $tp "_downloads"
New-Item -ItemType Directory -Force $tp, $dl | Out-Null

# ---------------- ONNX Runtime (NuGet package = zip) ----------------
$ortDir = Join-Path $tp "onnxruntime"
if (-not (Test-Path (Join-Path $ortDir "include\onnxruntime_cxx_api.h"))) {
    $pkg = if ($CpuOnly) { "microsoft.ml.onnxruntime" } else { "microsoft.ml.onnxruntime.gpu.windows" }
    $zip = Join-Path $dl "$pkg.$OrtVersion.zip"
    Write-Host "Downloading $pkg $OrtVersion from nuget.org..."
    Invoke-WebRequest "https://api.nuget.org/v3-flatcontainer/$pkg/$OrtVersion/$pkg.$OrtVersion.nupkg" -OutFile $zip -UseBasicParsing
    $x = Join-Path $dl "ort_x"
    if (Test-Path $x) { Remove-Item -Recurse -Force $x }
    Expand-Archive $zip -DestinationPath $x
    New-Item -ItemType Directory -Force (Join-Path $ortDir "include"), (Join-Path $ortDir "lib") | Out-Null
    $inc = Get-ChildItem $x -Recurse -Filter onnxruntime_cxx_api.h | Select-Object -First 1
    Copy-Item (Join-Path $inc.DirectoryName "*") (Join-Path $ortDir "include")
    Copy-Item (Join-Path $x "runtimes\win-x64\native\*") (Join-Path $ortDir "lib")
    Remove-Item -Recurse -Force $x
    Write-Host "ONNX Runtime $OrtVersion -> $ortDir"
} else { Write-Host "ONNX Runtime already present" }

# ---------------- OpenCV ----------------
$cvDir = Join-Path $tp "opencv"
if (-not (Test-Path (Join-Path $cvDir "build\OpenCVConfig.cmake"))) {
    $exe = Join-Path $dl "opencv-$OpenCvVersion-windows.exe"
    Write-Host "Downloading OpenCV $OpenCvVersion..."
    Invoke-WebRequest "https://github.com/opencv/opencv/releases/download/$OpenCvVersion/opencv-$OpenCvVersion-windows.exe" -OutFile $exe -UseBasicParsing
    # 7-Zip self-extractor; use 7z.exe if installed, otherwise let it extract itself.
    $7z = @("$env:ProgramFiles\7-Zip\7z.exe", "${env:ProgramFiles(x86)}\7-Zip\7z.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($7z) { & $7z x $exe "-o$tp" -y | Out-Null } else { & $exe "-o$tp" -y | Out-Null }
    if (-not (Test-Path (Join-Path $cvDir "build\OpenCVConfig.cmake"))) { throw "OpenCV extraction failed" }
    Write-Host "OpenCV $OpenCvVersion -> $cvDir"
} else { Write-Host "OpenCV already present" }

# ---------------- cuDNN 9 (needed by the CUDA / TensorRT providers) ----------------
$cudnnDir = Join-Path $tp "cudnn"
if (-not $CpuOnly -and -not (Test-Path (Join-Path $cudnnDir "nvidia\cudnn\bin\cudnn64_9.dll"))) {
    # --no-deps: cuBLAS and the CUDA runtime come from the installed CUDA 13 toolkit.
    Write-Host "Installing cuDNN 9 for CUDA 13 into $cudnnDir (pip, ~600 MB)..."
    python -m pip install --no-deps --target $cudnnDir nvidia-cudnn-cu13
} elseif (-not $CpuOnly) { Write-Host "cuDNN already present" }

Write-Host ""
Write-Host "Done. Next:"
Write-Host "  cmake --preset windows"
Write-Host "  cmake --build --preset windows-release"
