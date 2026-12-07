
cmake_minimum_required(VERSION 3.25)

project(FP_PasswordHashBenchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

# Parallel processing
find_package(OpenMP REQUIRED COMPONENTS CXX)

# GPU libraries
find_package(CUDAToolkit REQUIRED)

# Cryptographic libraries
find_package(OpenSSL REQUIRED)

# Executable
add_executable(
    FP_PasswordHashBenchmark
    Source/FP_Main.cpp
    Source/FP_CUDA.cu
    Source/FP_Candidates.cpp
    Source/FP_SHA256.cpp
    Source/FP_Scrypt.cpp
    Source/FP_Sequential.cpp
    Source/FP_OpenMP.cpp
    Source/FP_Verification.cpp
    Source/FP_Benchmark.cpp
)

target_include_directories(FP_PasswordHashBenchmark
    PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/Source"
)

# Dependencies
target_link_libraries(FP_PasswordHashBenchmark
    PRIVATE
    OpenMP::OpenMP_CXX
    CUDA::cudart
    OpenSSL::Crypto
)
