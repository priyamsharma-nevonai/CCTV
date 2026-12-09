cmake_minimum_required(VERSION 3.21)
project(cctv_edge VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(CCTV_BUILD_TESTS "Build unit tests" ON)
option(CCTV_ENABLE_ASAN "Build with AddressSanitizer (memory-error checking)" OFF)
set(ONNXRUNTIME_ROOT "${CMAKE_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "Extracted ONNX Runtime package")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---- dependencies -------------------------------------------------------------------
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui)
message(STATUS "OpenCV ${OpenCV_VERSION} from ${OpenCV_DIR}")
# Face recognition (YuNet + SFace) also needs objdetect + dnn.
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui objdetect dnn)

find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h
  HINTS "${ONNXRUNTIME_ROOT}/include" "${ONNXRUNTIME_ROOT}/include/onnxruntime"
        /usr/include/onnxruntime /usr/local/include/onnxruntime)
find_library(ORT_LIBRARY onnxruntime HINTS "${ONNXRUNTIME_ROOT}/lib" /usr/lib /usr/local/lib)
if(NOT ORT_INCLUDE_DIR OR NOT ORT_LIBRARY)
  message(FATAL_ERROR "ONNX Runtime not found. Run scripts/setup_deps_windows.ps1 or set -DONNXRUNTIME_ROOT=<path>")
endif()
message(STATUS "ONNX Runtime: ${ORT_LIBRARY}")

# ---- warnings / sanitizers ----------------------------------------------------------
add_library(cctv_options INTERFACE)
if(MSVC)
  target_compile_options(cctv_options INTERFACE /W4 /permissive- /utf-8 /Zc:__cplusplus /MP
                                                /wd4244 /wd4267 /wd4100)
  target_compile_definitions(cctv_options INTERFACE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
  if(CCTV_ENABLE_ASAN)
    target_compile_options(cctv_options INTERFACE /fsanitize=address /Zi)
  endif()
else()
  target_compile_options(cctv_options INTERFACE -Wall -Wextra -Wpedantic -Wno-unused-parameter)
  if(CCTV_ENABLE_ASAN)
    target_compile_options(cctv_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(cctv_options INTERFACE -fsanitize=address,undefined)
  endif()
endif()

# ---- core library (everything but main) ---------------------------------------------
add_library(cctv_core STATIC
  src/config/config.cpp
  src/adapters/camera_adapter.cpp
  src/ingest/clip_buffer.cpp
  src/ingest/stream_reader.cpp
  src/infer/detector.cpp
  src/track/tracker.cpp
  src/analytics/analytics.cpp
  src/events/events.cpp
  src/pipeline/pipeline.cpp
)
target_include_directories(cctv_core PUBLIC src)
target_include_directories(cctv_core SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS} ${ORT_INCLUDE_DIR})
target_link_libraries(cctv_core PUBLIC ${OpenCV_LIBS} ${ORT_LIBRARY} cctv_options)
find_package(Threads REQUIRED)
target_link_libraries(cctv_core PUBLIC Threads::Threads)

add_executable(cctv_edge src/main.cpp)
target_link_libraries(cctv_edge PRIVATE cctv_core)

# ---- Windows: copy runtime DLLs next to the exe --------------------------------------
if(WIN32)
  file(GLOB ORT_DLLS "${ONNXRUNTIME_ROOT}/lib/*.dll")
  file(GLOB OPENCV_DLLS "${OpenCV_DIR}/x64/*/bin/opencv_world*.dll"
                        "${OpenCV_DIR}/x64/*/bin/opencv_videoio_ffmpeg*.dll"
                        "${OpenCV_DIR}/bin/*.dll")
  list(FILTER OPENCV_DLLS EXCLUDE REGEX "[0-9]d\\.dll$")  # skip the 130 MB debug build
  set(RUNTIME_DLLS ${ORT_DLLS} ${OPENCV_DLLS})
  # cuDNN 9 (pip package nvidia-cudnn-cu13 installed into third_party/cudnn by the setup
  # script). Only the app needs it, not the tests. cuBLAS/cudart come from the CUDA toolkit.
  file(GLOB CUDNN_DLLS "${CMAKE_SOURCE_DIR}/third_party/cudnn/nvidia/cudnn/bin/*.dll")
  if(RUNTIME_DLLS)
    add_custom_command(TARGET cctv_edge POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different ${RUNTIME_DLLS} ${CUDNN_DLLS} $<TARGET_FILE_DIR:cctv_edge>
      COMMENT "Copying OpenCV / ONNX Runtime / cuDNN DLLs")
  endif()
endif()

# ---- tests --------------------------------------------------------------------------
if(CCTV_BUILD_TESTS)
  enable_testing()
  add_executable(cctv_tests tests/test_core.cpp)
  target_link_libraries(cctv_tests PRIVATE cctv_core)
  if(WIN32 AND RUNTIME_DLLS)
    add_custom_command(TARGET cctv_tests POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different ${RUNTIME_DLLS} $<TARGET_FILE_DIR:cctv_tests>)
  endif()
  add_test(NAME cctv_tests COMMAND cctv_tests)
endif()

# ---- face recognition (optional at run time: config/face.yaml) -----------------------
target_sources(cctv_core PRIVATE src/face/face.cpp)
if(MINGW)  # scripts/build_mingw.ps1: supplies a CRT function that msvcrt.dll lacks
  target_sources(cctv_core PRIVATE src/compat/mingw_compat.cpp)
endif()

# Enrolment / test tool: cctv_face list | test <image> | enroll <name> <source>
add_executable(cctv_face src/face/face_tool.cpp)
target_link_libraries(cctv_face PRIVATE cctv_core)
if(WIN32 AND RUNTIME_DLLS)
  add_custom_command(TARGET cctv_face POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${RUNTIME_DLLS} $<TARGET_FILE_DIR:cctv_face>)
endif()

# Number-plate text reader (OCR): library part + cctv_plate read <image>
target_sources(cctv_core PRIVATE src/plate/plate.cpp)
add_executable(cctv_plate src/plate/plate_tool.cpp)
target_link_libraries(cctv_plate PRIVATE cctv_core)

# Webcam relay: serves a local webcam at full resolution as an MJPEG URL (see cam_relay.cpp)
if(WIN32)
  add_executable(cctv_cam src/face/cam_relay.cpp)
  target_link_libraries(cctv_cam PRIVATE cctv_core ws2_32)
endif()

if(CCTV_BUILD_TESTS)
  add_executable(cctv_face_tests tests/test_face.cpp)
  target_link_libraries(cctv_face_tests PRIVATE cctv_core)
  add_test(NAME cctv_face_tests COMMAND cctv_face_tests)
endif()
