# Builds the project with 64-bit MinGW-w64 (w64devkit-x64) on a PC that has no Visual Studio.
# Status: the OpenCV step and the face code were built and run this way with the 32-bit
# w64devkit; the final 64-bit link against ONNX Runtime has not been run yet.
#   powershell -ExecutionPolicy Bypass -File scripts\build_mingw.ps1 -Toolchain "C:\w64devkit-x64\w64devkit\bin"
#
# The prebuilt OpenCV in third_party\opencv is for Visual Studio only, so the first run
# compiles a static OpenCV from third_party\opencv\sources (10-20 min, once) into
# third_party\opencv-mingw. Output: build-mingw\cctv_edge.exe, cctv_face.exe, tests.
# The Visual Studio build (cmake --preset windows) is not affected and still works.
param(
    [Parameter(Mandatory = $true)]
    [string]$Toolchain,   # 64-bit w64devkit bin folder (g++.exe, cmake.exe, ninja.exe)
    [int]$Jobs = [Math]::Max(2, [Environment]::ProcessorCount - 2)
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path (Join-Path $Toolchain "g++.exe"))) { throw "g++.exe not found in $Toolchain (pass -Toolchain <w64devkit bin folder>)" }
$env:PATH = "$Toolchain;$env:PATH"
# ONNX Runtime is 64-bit only: a 32-bit toolchain (i686-w64-mingw32) compiles but cannot link.
$target = (& g++ -dumpmachine).Trim()
if ($target -notlike "x86_64*") { throw "This toolchain targets $target. A 64-bit one is needed (w64devkit-x64-*.7z.exe from github.com/skeeto/w64devkit/releases)." }
$r = $root -replace '\\', '/'

function Invoke-Native { & $args[0] @($args | Select-Object -Skip 1); if ($LASTEXITCODE -ne 0) { throw "$($args[0]) failed with exit code $LASTEXITCODE" } }

# ---------------- OpenCV (static, only the modules the project uses) ----------------
$cvInstall = "$r/third_party/opencv-mingw"
if (-not (Test-Path "$cvInstall/OpenCVConfig.cmake")) {
    if (-not (Test-Path "$r/third_party/opencv/sources/CMakeLists.txt")) { throw "third_party\opencv\sources missing: run scripts\setup_deps_windows.ps1 first" }
    Write-Host "Building OpenCV for MinGW (one time, 10-20 min)..."
    Invoke-Native cmake -S "$r/third_party/opencv/sources" -B "$r/third_party/_build_opencv_mingw" -G Ninja `
        -DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_PREFIX=$cvInstall" -DBUILD_SHARED_LIBS=OFF `
        "-DBUILD_LIST=core,imgproc,imgcodecs,videoio,highgui,dnn,objdetect,calib3d,features2d,flann" `
        -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF `
        -DBUILD_opencv_python3=OFF -DBUILD_opencv_python2=OFF -DBUILD_opencv_js=OFF `
        -DWITH_OPENCL=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_OPENEXR=OFF -DWITH_TIFF=OFF -DWITH_WEBP=OFF `
        -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_AVIF=OFF -DWITH_JPEGXL=OFF -DWITH_ADE=OFF -DWITH_MSMF=OFF `
        -DWITH_DSHOW=ON -DWITH_FFMPEG=ON -DWITH_OBSENSOR=OFF -DWITH_1394=OFF -DWITH_GSTREAMER=OFF -DWITH_EIGEN=OFF `
        -DWITH_LAPACK=OFF -DWITH_OPENVINO=OFF -DWITH_VTK=OFF -DWITH_QUIRC=OFF -DWITH_IMGCODEC_HDR=OFF `
        -DWITH_IMGCODEC_SUNRASTER=OFF -DWITH_IMGCODEC_PXM=OFF -DWITH_IMGCODEC_PFM=OFF -DWITH_IMGCODEC_GIF=OFF `
        -DENABLE_PRECOMPILED_HEADERS=OFF -DOPENCV_GENERATE_SETUPVARS=OFF
    Invoke-Native cmake --build "$r/third_party/_build_opencv_mingw" --target install -j $Jobs
} else { Write-Host "OpenCV (MinGW) already built" }

# ---------------- the project ----------------
Invoke-Native cmake -S $r -B "$r/build-mingw" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DOpenCV_DIR=$cvInstall/x64/mingw/staticlib" `
    "-DONNXRUNTIME_ROOT=$r/third_party/onnxruntime"
Invoke-Native cmake --build "$r/build-mingw" -j $Jobs

# Runtime DLLs next to the exes: ONNX Runtime (+ cuDNN if present) and OpenCV's FFmpeg
# plugin, which is what opens RTSP / MJPEG / video files.
$out = Join-Path $root "build-mingw"
$dlls = @(Get-ChildItem (Join-Path $root "third_party\onnxruntime\lib\*.dll"))
$dlls += @(Get-ChildItem (Join-Path $root "third_party\opencv\build\bin\opencv_videoio_ffmpeg*_64.dll") -ErrorAction SilentlyContinue)
$dlls += @(Get-ChildItem (Join-Path $root "third_party\cudnn\nvidia\cudnn\bin\*.dll") -ErrorAction SilentlyContinue)
# CUDA 13 runtime for PCs without the CUDA toolkit (GPU inference instead of CPU):
#   python -m pip install --no-deps --target third_party\cuda13 nvidia-cublas nvidia-cuda-runtime nvidia-cufft nvidia-curand
$dlls += @(Get-ChildItem (Join-Path $root "third_party\cuda13\nvidia\cu13\bin\x86_64\*.dll") -ErrorAction SilentlyContinue)
foreach ($d in $dlls) {
    $dst = Join-Path $out $d.Name
    if (-not (Test-Path $dst) -or (Get-Item $dst).Length -ne $d.Length) { Copy-Item $d.FullName $dst }
}

Write-Host ""
Write-Host "Done. Run from the project folder:"
Write-Host "  .\build-mingw\cctv_face.exe enroll ""Your Name"" 0"
Write-Host "  .\build-mingw\cctv_edge.exe --config config\cameras.yaml"

