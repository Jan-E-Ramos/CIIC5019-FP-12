#include "FP_CUDA.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ============================================================
// CUDA error handling and timing helpers
// ============================================================

static void FP_CheckCUDA(
    cudaError_t status,
    const char* operation
)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(
            std::string(operation) + ": " +
            cudaGetErrorString(status)
        );
    }
}

using FP_Clock = std::chrono::steady_clock;

static double FP_ElapsedMilliseconds(
    FP_Clock::time_point start,
    FP_Clock::time_point end
)
{
    return std::chrono::duration<double, std::milli>(
        end - start
    ).count();
}

// ============================================================
// SHA-256 constants stored in GPU constant memory
// ============================================================

__device__ __constant__ uint32_t FP_SHA256_K[64] =
{
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
    0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

// ============================================================
// SHA-256 helper functions
// ============================================================

__device__ __forceinline__
uint32_t FP_RotateRight(uint32_t value, unsigned int bits)
{
    return (value >> bits) | (value << (32 - bits));
}

// ============================================================
// SHA-256 implementation for one message block
// Supports messages up to 55 bytes (one padded 64-byte block).
// ============================================================

__device__
void FP_SHA256OneBlock(
    const unsigned char* input,
    unsigned int inputLength,
    unsigned char* output
)
{
    unsigned char block[64] = {};

    for (unsigned int i = 0; i < inputLength; i++)
    {
        block[i] = input[i];
    }

    block[inputLength] = 0x80;

    const uint64_t bitLength =
        static_cast<uint64_t>(inputLength) * 8;

    for (int i = 0; i < 8; i++)
    {
        block[63 - i] =
            static_cast<unsigned char>(
                bitLength >> (i * 8)
            );
    }

    uint32_t words[64];

    for (int i = 0; i < 16; i++)
    {
        words[i] =
            (static_cast<uint32_t>(block[i * 4]) << 24) |
            (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
            (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
            (static_cast<uint32_t>(block[i * 4 + 3]));
    }

    for (int i = 16; i < 64; i++)
    {
        const uint32_t s0 =
            FP_RotateRight(words[i - 15], 7) ^
            FP_RotateRight(words[i - 15], 18) ^
            (words[i - 15] >> 3);

        const uint32_t s1 =
            FP_RotateRight(words[i - 2], 17) ^
            FP_RotateRight(words[i - 2], 19) ^
            (words[i - 2] >> 10);

        words[i] =
            words[i - 16] + s0 +
            words[i - 7] + s1;
    }

    uint32_t a = 0x6a09e667;
    uint32_t b = 0xbb67ae85;
    uint32_t c = 0x3c6ef372;
    uint32_t d = 0xa54ff53a;
    uint32_t e = 0x510e527f;
    uint32_t f = 0x9b05688c;
    uint32_t g = 0x1f83d9ab;
    uint32_t h = 0x5be0cd19;

    for (int i = 0; i < 64; i++)
    {
        const uint32_t S1 =
            FP_RotateRight(e, 6) ^
            FP_RotateRight(e, 11) ^
            FP_RotateRight(e, 25);

        const uint32_t choice =
            (e & f) ^ (~e & g);

        const uint32_t temp1 =
            h + S1 + choice +
            FP_SHA256_K[i] + words[i];

        const uint32_t S0 =
            FP_RotateRight(a, 2) ^
            FP_RotateRight(a, 13) ^
            FP_RotateRight(a, 22);

        const uint32_t majority =
            (a & b) ^ (a & c) ^ (b & c);

        const uint32_t temp2 =
            S0 + majority;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    const uint32_t hash[8] =
    {
        0x6a09e667 + a,
        0xbb67ae85 + b,
        0x3c6ef372 + c,
        0xa54ff53a + d,
        0x510e527f + e,
        0x9b05688c + f,
        0x1f83d9ab + g,
        0x5be0cd19 + h
    };

    for (int i = 0; i < 8; i++)
    {
        for (int j = 0; j < 4; j++)
        {
            output[i * 4 + j] =
                static_cast<unsigned char>(
                    hash[i] >> (24 - j * 8)
                );
        }
    }
}

// ============================================================
// CUDA kernel: one GPU thread hashes one candidate.
// ============================================================

__global__
void FP_SHA256Kernel(
    const unsigned char* inputs,
    const unsigned int* lengths,
    unsigned char* outputs,
    std::size_t count,
    std::size_t stride
)
{
    const std::size_t index =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= count)
        return;

    const unsigned char* candidate =
        inputs + index * stride;

    unsigned char* digest =
        outputs + index * 32;

    FP_SHA256OneBlock(
        candidate,
        lengths[index],
        digest
    );
}

// ============================================================
// Main CUDA benchmark interface
// ============================================================

namespace FP
{
    FP_CUDAResult FP_RunCUDASHA256(
        const std::vector<std::string>& candidates,
        int threadsPerBlock
    )
    {
        if (threadsPerBlock <= 0)
        {
            throw std::invalid_argument(
                "Threads per block must be positive."
            );
        }

        FP_CUDAResult result;

        if (candidates.empty())
            return result;

        const auto totalStart = FP_Clock::now();

        // ----------------------------------------------------
        // 1. Host-side input preparation
        // ----------------------------------------------------

        const auto preparationStart = FP_Clock::now();

        std::size_t maximumLength = 0;

        for (const auto& candidate : candidates)
        {
            if (candidate.size() > 55)
            {
                throw std::invalid_argument(
                    "CUDA SHA-256 currently supports "
                    "messages up to 55 bytes."
                );
            }

            maximumLength =
                std::max(maximumLength, candidate.size());
        }

        const std::size_t stride =
            std::max<std::size_t>(maximumLength, 1);

        const std::size_t count = candidates.size();

        if (count > std::numeric_limits<std::size_t>::max() / stride)
        {
            throw std::length_error(
                "CUDA input buffer is too large."
            );
        }

        if (count > std::numeric_limits<std::size_t>::max() / 32)
        {
            throw std::length_error(
                "CUDA output buffer is too large."
            );
        }

        std::vector<unsigned char> hostInputs(count * stride, 0);
        std::vector<unsigned int> hostLengths(count);
        std::vector<unsigned char> hostOutputs(count * 32);

        for (std::size_t i = 0; i < count; i++)
        {
            hostLengths[i] =
                static_cast<unsigned int>(candidates[i].size());

            std::copy(
                candidates[i].begin(),
                candidates[i].end(),
                hostInputs.begin() + i * stride
            );
        }

        result.hostPreparationMilliseconds =
            FP_ElapsedMilliseconds(
                preparationStart,
                FP_Clock::now()
            );

        // ----------------------------------------------------
        // 2. CUDA device discovery and event setup
        // ----------------------------------------------------

        unsigned char* deviceInputs = nullptr;
        unsigned int* deviceLengths = nullptr;
        unsigned char* deviceOutputs = nullptr;

        cudaEvent_t startEvent = nullptr;
        cudaEvent_t stopEvent = nullptr;

        const auto setupStart = FP_Clock::now();

        try
        {
            int deviceCount = 0;

            FP_CheckCUDA(
                cudaGetDeviceCount(&deviceCount),
                "CUDA device detection"
            );

            if (deviceCount == 0)
            {
                throw std::runtime_error(
                    "No CUDA-compatible GPU was detected."
                );
            }

            cudaDeviceProp properties{};

            FP_CheckCUDA(
                cudaGetDeviceProperties(&properties, 0),
                "CUDA device properties"
            );

            if (threadsPerBlock > properties.maxThreadsPerBlock)
            {
                throw std::invalid_argument(
                    "Requested block size exceeds "
                    "the GPU's maximum."
                );
            }

            FP_CheckCUDA(
                cudaEventCreate(&startEvent),
                "CUDA start event creation"
            );

            FP_CheckCUDA(
                cudaEventCreate(&stopEvent),
                "CUDA stop event creation"
            );

            result.deviceSetupMilliseconds =
                FP_ElapsedMilliseconds(
                    setupStart,
                    FP_Clock::now()
                );

            // ------------------------------------------------
            // 3. Device memory allocation
            // ------------------------------------------------

            const auto allocationStart = FP_Clock::now();

            FP_CheckCUDA(
                cudaMalloc(
                    reinterpret_cast<void**>(&deviceInputs),
                    hostInputs.size()
                ),
                "CUDA input allocation"
            );

            FP_CheckCUDA(
                cudaMalloc(
                    reinterpret_cast<void**>(&deviceLengths),
                    count * sizeof(unsigned int)
                ),
                "CUDA length allocation"
            );

            FP_CheckCUDA(
                cudaMalloc(
                    reinterpret_cast<void**>(&deviceOutputs),
                    hostOutputs.size()
                ),
                "CUDA output allocation"
            );

            result.deviceAllocationMilliseconds =
                FP_ElapsedMilliseconds(
                    allocationStart,
                    FP_Clock::now()
                );

            // ------------------------------------------------
            // 4. Host-to-device transfer
            // Synchronous cudaMemcpy calls are timed with the
            // host clock, so the result includes API/staging cost.
            // ------------------------------------------------

            const auto h2dStart = FP_Clock::now();

            FP_CheckCUDA(
                cudaMemcpy(
                    deviceInputs,
                    hostInputs.data(),
                    hostInputs.size(),
                    cudaMemcpyHostToDevice
                ),
                "CUDA input transfer"
            );

            FP_CheckCUDA(
                cudaMemcpy(
                    deviceLengths,
                    hostLengths.data(),
                    count * sizeof(unsigned int),
                    cudaMemcpyHostToDevice
                ),
                "CUDA length transfer"
            );

            result.hostToDeviceMilliseconds =
                FP_ElapsedMilliseconds(
                    h2dStart,
                    FP_Clock::now()
                );

            // ------------------------------------------------
            // 5. Kernel execution (CUDA event timing)
            // ------------------------------------------------

            const unsigned int blocks =
                static_cast<unsigned int>(
                    (count + static_cast<std::size_t>(threadsPerBlock) - 1) /
                    static_cast<std::size_t>(threadsPerBlock)
                );

            FP_CheckCUDA(
                cudaEventRecord(startEvent),
                "CUDA start event"
            );

            FP_SHA256Kernel<<<blocks, threadsPerBlock>>>(
                deviceInputs,
                deviceLengths,
                deviceOutputs,
                count,
                stride
            );

            FP_CheckCUDA(
                cudaGetLastError(),
                "CUDA kernel launch"
            );

            FP_CheckCUDA(
                cudaEventRecord(stopEvent),
                "CUDA stop event"
            );

            FP_CheckCUDA(
                cudaEventSynchronize(stopEvent),
                "CUDA kernel synchronization"
            );

            float kernelTime = 0.0f;

            FP_CheckCUDA(
                cudaEventElapsedTime(
                    &kernelTime,
                    startEvent,
                    stopEvent
                ),
                "CUDA kernel timing"
            );

            result.kernelMilliseconds = kernelTime;

            // ------------------------------------------------
            // 6. Device-to-host transfer
            // ------------------------------------------------

            const auto d2hStart = FP_Clock::now();

            FP_CheckCUDA(
                cudaMemcpy(
                    hostOutputs.data(),
                    deviceOutputs,
                    hostOutputs.size(),
                    cudaMemcpyDeviceToHost
                ),
                "CUDA output transfer"
            );

            result.deviceToHostMilliseconds =
                FP_ElapsedMilliseconds(
                    d2hStart,
                    FP_Clock::now()
                );

            // ------------------------------------------------
            // 7. Release CUDA resources
            // ------------------------------------------------

            const auto cleanupStart = FP_Clock::now();

            FP_CheckCUDA(
                cudaEventDestroy(startEvent),
                "CUDA start event destruction"
            );
            startEvent = nullptr;

            FP_CheckCUDA(
                cudaEventDestroy(stopEvent),
                "CUDA stop event destruction"
            );
            stopEvent = nullptr;

            FP_CheckCUDA(
                cudaFree(deviceInputs),
                "CUDA input deallocation"
            );
            deviceInputs = nullptr;

            FP_CheckCUDA(
                cudaFree(deviceLengths),
                "CUDA length deallocation"
            );
            deviceLengths = nullptr;

            FP_CheckCUDA(
                cudaFree(deviceOutputs),
                "CUDA output deallocation"
            );
            deviceOutputs = nullptr;

            result.deviceCleanupMilliseconds =
                FP_ElapsedMilliseconds(
                    cleanupStart,
                    FP_Clock::now()
                );
        }
        catch (...)
        {
            if (startEvent)
                cudaEventDestroy(startEvent);

            if (stopEvent)
                cudaEventDestroy(stopEvent);

            if (deviceInputs)
                cudaFree(deviceInputs);

            if (deviceLengths)
                cudaFree(deviceLengths);

            if (deviceOutputs)
                cudaFree(deviceOutputs);

            throw;
        }

        // ----------------------------------------------------
        // 8. Convert raw digests to hexadecimal strings
        // ----------------------------------------------------

        const auto postprocessingStart = FP_Clock::now();

        static constexpr char hex[] =
            "0123456789abcdef";

        result.outputs.reserve(count);

        for (std::size_t i = 0; i < count; i++)
        {
            std::string digest;
            digest.reserve(64);

            for (int j = 0; j < 32; j++)
            {
                const unsigned char byte =
                    hostOutputs[i * 32 + j];

                digest.push_back(hex[byte >> 4]);
                digest.push_back(hex[byte & 0x0f]);
            }

            result.outputs.push_back(std::move(digest));
        }

        result.hostPostprocessingMilliseconds =
            FP_ElapsedMilliseconds(
                postprocessingStart,
                FP_Clock::now()
            );

        result.totalMilliseconds =
            FP_ElapsedMilliseconds(
                totalStart,
                FP_Clock::now()
            );

        return result;
    }
}
