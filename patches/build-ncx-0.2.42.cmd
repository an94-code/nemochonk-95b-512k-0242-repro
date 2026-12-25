@echo off
rem PR #10670 rebase build: standalone ncx from Strata 0.2.42 source (P3-95B tree copy) + Turing sm_75 FP16 MMA prefill
rem (GDP WY C=16 + Q4_0/Q8_0 MQA prefill) -- separate build dir, 0.2.42-C / P3-95B binary untouched
setlocal
call "C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "PATH=D:\PY\Scripts;%PATH%"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "SRC=D:\DSH\Strata-0.2.42-src-10670\engine\src\nemochonk"
set "BLD=D:\DSH\strata-0.2.42-10670-build"
if not exist "%BLD%" mkdir "%BLD%"
cmake -G Ninja -S "%SRC%" -B "%BLD%" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=75;89" "-DCMAKE_CUDA_COMPILER=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0/bin/nvcc.exe" "-DCUDAToolkit_ROOT=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0"
if errorlevel 1 exit /b 1
cmake --build "%BLD%" -j 6 --target ncx
exit /b %errorlevel%
