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
// Shared CUDA error handling and timing helpers
// ============================================================

static void FP_CheckCUDA(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status)
        );
    }
}

using FP_Clock = std::chrono::steady_clock;

static double FP_ElapsedMilliseconds(
    FP_Clock::time_point start,
    FP_Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - start).count();
}

static void FP_ValidateCandidates(
    const std::vector<std::string>& candidates,
    std::size_t& maximumLength)
{
    maximumLength = 0;
    for (const auto& candidate : candidates)
    {
        if (candidate.size() > 55)
        {
            throw std::invalid_argument(
                "CUDA SHA-256 currently supports messages up to 55 bytes."
            );
        }
        maximumLength = std::max(maximumLength, candidate.size());
    }
}

static void FP_ValidateBlockSize(int threadsPerBlock, int maximumThreads)
{
    if (threadsPerBlock <= 0 || threadsPerBlock > maximumThreads)
    {
        throw std::invalid_argument(
            "Requested CUDA block size is invalid for this device."
        );
    }
}

static unsigned int FP_CalculateGridSize(
    std::size_t count,
    int threadsPerBlock)
{
    const std::size_t blocks =
        (count + static_cast<std::size_t>(threadsPerBlock) - 1) /
        static_cast<std::size_t>(threadsPerBlock);

    if (blocks > std::numeric_limits<unsigned int>::max())
    {
        throw std::length_error("CUDA grid size exceeds supported range.");
    }
    return static_cast<unsigned int>(blocks);
}

// ============================================================
// SHA-256 constants in GPU constant memory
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

__device__ __forceinline__
uint32_t FP_RotateRight(uint32_t value, unsigned int bits)
{
    return (value >> bits) | (value << (32 - bits));
}

// ============================================================
// Original SHA-256 kernel helpers and kernel (baseline)
// ============================================================

__device__
void FP_SHA256OneBlock(
    const unsigned char* input,
    unsigned int inputLength,
    unsigned char* output)
{
    unsigned char block[64] = {};

    for (unsigned int i = 0; i < inputLength; ++i)
        block[i] = input[i];

    block[inputLength] = 0x80;

    const uint64_t bitLength = static_cast<uint64_t>(inputLength) * 8;
    for (int i = 0; i < 8; ++i)
        block[63 - i] = static_cast<unsigned char>(bitLength >> (i * 8));

    uint32_t words[64];
    for (int i = 0; i < 16; ++i)
    {
        words[i] =
            (static_cast<uint32_t>(block[i * 4]) << 24) |
            (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
            (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
            static_cast<uint32_t>(block[i * 4 + 3]);
    }

    for (int i = 16; i < 64; ++i)
    {
        const uint32_t s0 =
            FP_RotateRight(words[i - 15], 7) ^
            FP_RotateRight(words[i - 15], 18) ^ (words[i - 15] >> 3);
        const uint32_t s1 =
            FP_RotateRight(words[i - 2], 17) ^
            FP_RotateRight(words[i - 2], 19) ^ (words[i - 2] >> 10);
        words[i] = words[i - 16] + s0 + words[i - 7] + s1;
    }

    uint32_t a = 0x6a09e667, b = 0xbb67ae85;
    uint32_t c = 0x3c6ef372, d = 0xa54ff53a;
    uint32_t e = 0x510e527f, f = 0x9b05688c;
    uint32_t g = 0x1f83d9ab, h = 0x5be0cd19;

    for (int i = 0; i < 64; ++i)
    {
        const uint32_t s1 =
            FP_RotateRight(e, 6) ^ FP_RotateRight(e, 11) ^ FP_RotateRight(e, 25);
        const uint32_t choice = (e & f) ^ (~e & g);
        const uint32_t temp1 = h + s1 + choice + FP_SHA256_K[i] + words[i];
        const uint32_t s0 =
            FP_RotateRight(a, 2) ^ FP_RotateRight(a, 13) ^ FP_RotateRight(a, 22);
        const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = s0 + majority;

        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }

    const uint32_t hash[8] =
    {
        0x6a09e667 + a, 0xbb67ae85 + b,
        0x3c6ef372 + c, 0xa54ff53a + d,
        0x510e527f + e, 0x9b05688c + f,
        0x1f83d9ab + g, 0x5be0cd19 + h
    };

    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 4; ++j)
            output[i * 4 + j] =
                static_cast<unsigned char>(hash[i] >> (24 - j * 8));
}

__global__
void FP_SHA256Kernel(
    const unsigned char* inputs,
    const unsigned int* lengths,
    unsigned char* outputs,
    std::size_t count,
    std::size_t stride)
{
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;

    FP_SHA256OneBlock(
        inputs + index * stride,
        lengths[index],
        outputs + index * 32
    );
}

// ============================================================
// Optimized SHA-256 helpers
// ============================================================

// The optimized input is position-major: inputs[position * count + candidate].
// Thus, adjacent lanes read adjacent bytes for a fixed message position.
__device__ __forceinline__
uint32_t FP_LoadMessageWordPositionMajor(
    const unsigned char* inputs,
    std::size_t count,
    std::size_t candidateIndex,
    unsigned int messageLength,
    unsigned int wordIndex)
{
    uint32_t value = 0;
    const unsigned int firstPosition = wordIndex * 4;

    #pragma unroll
    for (unsigned int byteIndex = 0; byteIndex < 4; ++byteIndex)
    {
        const unsigned int position = firstPosition + byteIndex;
        unsigned int byteValue = 0;

        if (position < messageLength)
            byteValue = inputs[static_cast<std::size_t>(position) * count + candidateIndex];
        else if (position == messageLength)
            byteValue = 0x80;

        value = (value << 8) | byteValue;
    }
    return value;
}

__device__ __forceinline__
uint32_t FP_SmallSigma0(uint32_t x)
{
    return FP_RotateRight(x, 7) ^ FP_RotateRight(x, 18) ^ (x >> 3);
}

__device__ __forceinline__
uint32_t FP_SmallSigma1(uint32_t x)
{
    return FP_RotateRight(x, 17) ^ FP_RotateRight(x, 19) ^ (x >> 10);
}

// This round macro updates the d and h operands. The caller rotates the
// argument order on each round, avoiding a separate state-array allocation.
#define FP_SHA256_ROUND(a,b,c,d,e,f,g,h,w,k) do { \
    const uint32_t fp_big1 = FP_RotateRight((e), 6) ^ FP_RotateRight((e), 11) ^ FP_RotateRight((e), 25); \
    const uint32_t fp_choice = ((e) & (f)) ^ (~(e) & (g)); \
    const uint32_t fp_temp1 = (h) + fp_big1 + fp_choice + (k) + (w); \
    const uint32_t fp_big0 = FP_RotateRight((a), 2) ^ FP_RotateRight((a), 13) ^ FP_RotateRight((a), 22); \
    const uint32_t fp_majority = ((a) & (b)) ^ ((a) & (c)) ^ ((b) & (c)); \
    const uint32_t fp_temp2 = fp_big0 + fp_majority; \
    (d) += fp_temp1; \
    (h) = fp_temp1 + fp_temp2; \
} while (0)

// Optimized kernel:
// - No 64-byte message block array.
// - No 64-word message schedule.
// - The 16 message words are named scalars, enabling register allocation.
// - Input reads are position-major and output writes are word-major.
// - One thread processes one independent candidate.
__global__
void FP_SHA256KernelOptimized(
    const unsigned char* positionMajorInputs,
    const unsigned int* lengths,
    uint32_t* wordMajorOutputs,
    std::size_t count)
{
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;

    const unsigned int length = lengths[index];

    // One-block SHA-256 supports messages up to 55 bytes.
    // W0..W13 contain the message bytes and the 0x80 padding byte.
    uint32_t w0  = FP_LoadMessageWordPositionMajor(positionMajorInputs, count, index, length, 0);
    uint32_t w1  = FP_LoadMessageWordPositionMajor(positionMajorInputs, count, index, length, 1);
    uint32_t w2  = FP_LoadMessageWordPositionMajor(positionMajorInputs, count, index, length, 2);
    uint32_t w3  = FP_LoadMessageWordPositionMajor(positionMajorInputs, count, index, length, 3);
    uint32_t w4  = FP_LoadMessageWordPositionMajor(positionMajorInputs, count, index, length, 4);
    uint32_t w5  = FP_LoadMessageWordPositionMajor(positionMajorInputs, count, index, length, 5);
    uint32_t w6  = FP_LoadMessageWordPositionMajor(positionMajorInputs, count, index, length, 6);
    uint32_t w7  = FP_LoadMessageWordPositionMajor(positionMajorInputs, count, index, length, 7);
    uint32_t w8  = FP_LoadMessageWordPositionMajor(positionMajorInputs, count, index, length, 8);
    uint32_t w9  = FP_LoadMessageWordPositionMajor(positionMajorInputs, count, index, length, 9);
    uint32_t w10 = FP_LoadMessageWordPositionMajor(positionMajorInputs, count, index, length, 10);
    uint32_t w11 = FP_LoadMessageWordPositionMajor(positionMajorInputs, count, index, length, 11);
    uint32_t w12 = FP_LoadMessageWordPositionMajor(positionMajorInputs, count, index, length, 12);
    uint32_t w13 = FP_LoadMessageWordPositionMajor(positionMajorInputs, count, index, length, 13);
    uint32_t w14 = 0;
    uint32_t w15 = length * 8u;

    uint32_t a = 0x6a09e667, b = 0xbb67ae85;
    uint32_t c = 0x3c6ef372, d = 0xa54ff53a;
    uint32_t e = 0x510e527f, f = 0x9b05688c;
    uint32_t g = 0x1f83d9ab, h = 0x5be0cd19;

    // The schedule is expanded in place. Each update overwrites W[t mod 16]
    // only after all older values needed by that recurrence are available.
    // There is no dynamically indexed schedule array.
    FP_SHA256_ROUND(a, b, c, d, e, f, g, h, w0, 0x428a2f98u);
    FP_SHA256_ROUND(h, a, b, c, d, e, f, g, w1, 0x71374491u);
    FP_SHA256_ROUND(g, h, a, b, c, d, e, f, w2, 0xb5c0fbcfu);
    FP_SHA256_ROUND(f, g, h, a, b, c, d, e, w3, 0xe9b5dba5u);
    FP_SHA256_ROUND(e, f, g, h, a, b, c, d, w4, 0x3956c25bu);
    FP_SHA256_ROUND(d, e, f, g, h, a, b, c, w5, 0x59f111f1u);
    FP_SHA256_ROUND(c, d, e, f, g, h, a, b, w6, 0x923f82a4u);
    FP_SHA256_ROUND(b, c, d, e, f, g, h, a, w7, 0xab1c5ed5u);
    FP_SHA256_ROUND(a, b, c, d, e, f, g, h, w8, 0xd807aa98u);
    FP_SHA256_ROUND(h, a, b, c, d, e, f, g, w9, 0x12835b01u);
    FP_SHA256_ROUND(g, h, a, b, c, d, e, f, w10, 0x243185beu);
    FP_SHA256_ROUND(f, g, h, a, b, c, d, e, w11, 0x550c7dc3u);
    FP_SHA256_ROUND(e, f, g, h, a, b, c, d, w12, 0x72be5d74u);
    FP_SHA256_ROUND(d, e, f, g, h, a, b, c, w13, 0x80deb1feu);
    FP_SHA256_ROUND(c, d, e, f, g, h, a, b, w14, 0x9bdc06a7u);
    FP_SHA256_ROUND(b, c, d, e, f, g, h, a, w15, 0xc19bf174u);
    w0 = w0 + FP_SmallSigma0(w1) + w9 + FP_SmallSigma1(w14);
    FP_SHA256_ROUND(a, b, c, d, e, f, g, h, w0, 0xe49b69c1u);
    w1 = w1 + FP_SmallSigma0(w2) + w10 + FP_SmallSigma1(w15);
    FP_SHA256_ROUND(h, a, b, c, d, e, f, g, w1, 0xefbe4786u);
    w2 = w2 + FP_SmallSigma0(w3) + w11 + FP_SmallSigma1(w0);
    FP_SHA256_ROUND(g, h, a, b, c, d, e, f, w2, 0x0fc19dc6u);
    w3 = w3 + FP_SmallSigma0(w4) + w12 + FP_SmallSigma1(w1);
    FP_SHA256_ROUND(f, g, h, a, b, c, d, e, w3, 0x240ca1ccu);
    w4 = w4 + FP_SmallSigma0(w5) + w13 + FP_SmallSigma1(w2);
    FP_SHA256_ROUND(e, f, g, h, a, b, c, d, w4, 0x2de92c6fu);
    w5 = w5 + FP_SmallSigma0(w6) + w14 + FP_SmallSigma1(w3);
    FP_SHA256_ROUND(d, e, f, g, h, a, b, c, w5, 0x4a7484aau);
    w6 = w6 + FP_SmallSigma0(w7) + w15 + FP_SmallSigma1(w4);
    FP_SHA256_ROUND(c, d, e, f, g, h, a, b, w6, 0x5cb0a9dcu);
    w7 = w7 + FP_SmallSigma0(w8) + w0 + FP_SmallSigma1(w5);
    FP_SHA256_ROUND(b, c, d, e, f, g, h, a, w7, 0x76f988dau);
    w8 = w8 + FP_SmallSigma0(w9) + w1 + FP_SmallSigma1(w6);
    FP_SHA256_ROUND(a, b, c, d, e, f, g, h, w8, 0x983e5152u);
    w9 = w9 + FP_SmallSigma0(w10) + w2 + FP_SmallSigma1(w7);
    FP_SHA256_ROUND(h, a, b, c, d, e, f, g, w9, 0xa831c66du);
    w10 = w10 + FP_SmallSigma0(w11) + w3 + FP_SmallSigma1(w8);
    FP_SHA256_ROUND(g, h, a, b, c, d, e, f, w10, 0xb00327c8u);
    w11 = w11 + FP_SmallSigma0(w12) + w4 + FP_SmallSigma1(w9);
    FP_SHA256_ROUND(f, g, h, a, b, c, d, e, w11, 0xbf597fc7u);
    w12 = w12 + FP_SmallSigma0(w13) + w5 + FP_SmallSigma1(w10);
    FP_SHA256_ROUND(e, f, g, h, a, b, c, d, w12, 0xc6e00bf3u);
    w13 = w13 + FP_SmallSigma0(w14) + w6 + FP_SmallSigma1(w11);
    FP_SHA256_ROUND(d, e, f, g, h, a, b, c, w13, 0xd5a79147u);
    w14 = w14 + FP_SmallSigma0(w15) + w7 + FP_SmallSigma1(w12);
    FP_SHA256_ROUND(c, d, e, f, g, h, a, b, w14, 0x06ca6351u);
    w15 = w15 + FP_SmallSigma0(w0) + w8 + FP_SmallSigma1(w13);
    FP_SHA256_ROUND(b, c, d, e, f, g, h, a, w15, 0x14292967u);
    w0 = w0 + FP_SmallSigma0(w1) + w9 + FP_SmallSigma1(w14);
    FP_SHA256_ROUND(a, b, c, d, e, f, g, h, w0, 0x27b70a85u);
    w1 = w1 + FP_SmallSigma0(w2) + w10 + FP_SmallSigma1(w15);
    FP_SHA256_ROUND(h, a, b, c, d, e, f, g, w1, 0x2e1b2138u);
    w2 = w2 + FP_SmallSigma0(w3) + w11 + FP_SmallSigma1(w0);
    FP_SHA256_ROUND(g, h, a, b, c, d, e, f, w2, 0x4d2c6dfcu);
    w3 = w3 + FP_SmallSigma0(w4) + w12 + FP_SmallSigma1(w1);
    FP_SHA256_ROUND(f, g, h, a, b, c, d, e, w3, 0x53380d13u);
    w4 = w4 + FP_SmallSigma0(w5) + w13 + FP_SmallSigma1(w2);
    FP_SHA256_ROUND(e, f, g, h, a, b, c, d, w4, 0x650a7354u);
    w5 = w5 + FP_SmallSigma0(w6) + w14 + FP_SmallSigma1(w3);
    FP_SHA256_ROUND(d, e, f, g, h, a, b, c, w5, 0x766a0abbu);
    w6 = w6 + FP_SmallSigma0(w7) + w15 + FP_SmallSigma1(w4);
    FP_SHA256_ROUND(c, d, e, f, g, h, a, b, w6, 0x81c2c92eu);
    w7 = w7 + FP_SmallSigma0(w8) + w0 + FP_SmallSigma1(w5);
    FP_SHA256_ROUND(b, c, d, e, f, g, h, a, w7, 0x92722c85u);
    w8 = w8 + FP_SmallSigma0(w9) + w1 + FP_SmallSigma1(w6);
    FP_SHA256_ROUND(a, b, c, d, e, f, g, h, w8, 0xa2bfe8a1u);
    w9 = w9 + FP_SmallSigma0(w10) + w2 + FP_SmallSigma1(w7);
    FP_SHA256_ROUND(h, a, b, c, d, e, f, g, w9, 0xa81a664bu);
    w10 = w10 + FP_SmallSigma0(w11) + w3 + FP_SmallSigma1(w8);
    FP_SHA256_ROUND(g, h, a, b, c, d, e, f, w10, 0xc24b8b70u);
    w11 = w11 + FP_SmallSigma0(w12) + w4 + FP_SmallSigma1(w9);
    FP_SHA256_ROUND(f, g, h, a, b, c, d, e, w11, 0xc76c51a3u);
    w12 = w12 + FP_SmallSigma0(w13) + w5 + FP_SmallSigma1(w10);
    FP_SHA256_ROUND(e, f, g, h, a, b, c, d, w12, 0xd192e819u);
    w13 = w13 + FP_SmallSigma0(w14) + w6 + FP_SmallSigma1(w11);
    FP_SHA256_ROUND(d, e, f, g, h, a, b, c, w13, 0xd6990624u);
    w14 = w14 + FP_SmallSigma0(w15) + w7 + FP_SmallSigma1(w12);
    FP_SHA256_ROUND(c, d, e, f, g, h, a, b, w14, 0xf40e3585u);
    w15 = w15 + FP_SmallSigma0(w0) + w8 + FP_SmallSigma1(w13);
    FP_SHA256_ROUND(b, c, d, e, f, g, h, a, w15, 0x106aa070u);
    w0 = w0 + FP_SmallSigma0(w1) + w9 + FP_SmallSigma1(w14);
    FP_SHA256_ROUND(a, b, c, d, e, f, g, h, w0, 0x19a4c116u);
    w1 = w1 + FP_SmallSigma0(w2) + w10 + FP_SmallSigma1(w15);
    FP_SHA256_ROUND(h, a, b, c, d, e, f, g, w1, 0x1e376c08u);
    w2 = w2 + FP_SmallSigma0(w3) + w11 + FP_SmallSigma1(w0);
    FP_SHA256_ROUND(g, h, a, b, c, d, e, f, w2, 0x2748774cu);
    w3 = w3 + FP_SmallSigma0(w4) + w12 + FP_SmallSigma1(w1);
    FP_SHA256_ROUND(f, g, h, a, b, c, d, e, w3, 0x34b0bcb5u);
    w4 = w4 + FP_SmallSigma0(w5) + w13 + FP_SmallSigma1(w2);
    FP_SHA256_ROUND(e, f, g, h, a, b, c, d, w4, 0x391c0cb3u);
    w5 = w5 + FP_SmallSigma0(w6) + w14 + FP_SmallSigma1(w3);
    FP_SHA256_ROUND(d, e, f, g, h, a, b, c, w5, 0x4ed8aa4au);
    w6 = w6 + FP_SmallSigma0(w7) + w15 + FP_SmallSigma1(w4);
    FP_SHA256_ROUND(c, d, e, f, g, h, a, b, w6, 0x5b9cca4fu);
    w7 = w7 + FP_SmallSigma0(w8) + w0 + FP_SmallSigma1(w5);
    FP_SHA256_ROUND(b, c, d, e, f, g, h, a, w7, 0x682e6ff3u);
    w8 = w8 + FP_SmallSigma0(w9) + w1 + FP_SmallSigma1(w6);
    FP_SHA256_ROUND(a, b, c, d, e, f, g, h, w8, 0x748f82eeu);
    w9 = w9 + FP_SmallSigma0(w10) + w2 + FP_SmallSigma1(w7);
    FP_SHA256_ROUND(h, a, b, c, d, e, f, g, w9, 0x78a5636fu);
    w10 = w10 + FP_SmallSigma0(w11) + w3 + FP_SmallSigma1(w8);
    FP_SHA256_ROUND(g, h, a, b, c, d, e, f, w10, 0x84c87814u);
    w11 = w11 + FP_SmallSigma0(w12) + w4 + FP_SmallSigma1(w9);
    FP_SHA256_ROUND(f, g, h, a, b, c, d, e, w11, 0x8cc70208u);
    w12 = w12 + FP_SmallSigma0(w13) + w5 + FP_SmallSigma1(w10);
    FP_SHA256_ROUND(e, f, g, h, a, b, c, d, w12, 0x90befffau);
    w13 = w13 + FP_SmallSigma0(w14) + w6 + FP_SmallSigma1(w11);
    FP_SHA256_ROUND(d, e, f, g, h, a, b, c, w13, 0xa4506cebu);
    w14 = w14 + FP_SmallSigma0(w15) + w7 + FP_SmallSigma1(w12);
    FP_SHA256_ROUND(c, d, e, f, g, h, a, b, w14, 0xbef9a3f7u);
    w15 = w15 + FP_SmallSigma0(w0) + w8 + FP_SmallSigma1(w13);
    FP_SHA256_ROUND(b, c, d, e, f, g, h, a, w15, 0xc67178f2u);

    // Store one 32-bit digest word per output plane. Adjacent lanes write
    // adjacent words, producing coalesced global-memory stores.
    wordMajorOutputs[0 * count + index] = 0x6a09e667u + a;
    wordMajorOutputs[1 * count + index] = 0xbb67ae85u + b;
    wordMajorOutputs[2 * count + index] = 0x3c6ef372u + c;
    wordMajorOutputs[3 * count + index] = 0xa54ff53au + d;
    wordMajorOutputs[4 * count + index] = 0x510e527fu + e;
    wordMajorOutputs[5 * count + index] = 0x9b05688cu + f;
    wordMajorOutputs[6 * count + index] = 0x1f83d9abu + g;
    wordMajorOutputs[7 * count + index] = 0x5be0cd19u + h;
}

#undef FP_SHA256_ROUND

// ============================================================
// Original CUDA implementation: measured baseline
// ============================================================

namespace FP
{
    FP_CUDAResult FP_RunCUDASHA256(
        const std::vector<std::string>& candidates,
        int threadsPerBlock)
    {
        if (threadsPerBlock <= 0)
            throw std::invalid_argument("Threads per block must be positive.");

        FP_CUDAResult result;
        if (candidates.empty()) return result;

        const auto totalStart = FP_Clock::now();
        const auto preparationStart = FP_Clock::now();

        std::size_t maximumLength = 0;
        FP_ValidateCandidates(candidates, maximumLength);
        const std::size_t stride = std::max<std::size_t>(maximumLength, 1);
        const std::size_t count = candidates.size();

        if (count > std::numeric_limits<std::size_t>::max() / stride ||
            count > std::numeric_limits<std::size_t>::max() / 32)
            throw std::length_error("CUDA buffer size exceeds supported range.");

        std::vector<unsigned char> hostInputs(count * stride, 0);
        std::vector<unsigned int> hostLengths(count);
        std::vector<unsigned char> hostOutputs(count * 32);

        for (std::size_t i = 0; i < count; ++i)
        {
            hostLengths[i] = static_cast<unsigned int>(candidates[i].size());
            std::copy(candidates[i].begin(), candidates[i].end(),
                      hostInputs.begin() + i * stride);
        }

        result.hostPreparationMilliseconds =
            FP_ElapsedMilliseconds(preparationStart, FP_Clock::now());

        unsigned char* deviceInputs = nullptr;
        unsigned int* deviceLengths = nullptr;
        unsigned char* deviceOutputs = nullptr;
        cudaEvent_t startEvent = nullptr;
        cudaEvent_t stopEvent = nullptr;

        const auto setupStart = FP_Clock::now();
        try
        {
            int deviceCount = 0;
            FP_CheckCUDA(cudaGetDeviceCount(&deviceCount), "CUDA device detection");
            if (deviceCount == 0)
                throw std::runtime_error("No CUDA-compatible GPU was detected.");

            cudaDeviceProp properties{};
            FP_CheckCUDA(cudaGetDeviceProperties(&properties, 0), "CUDA device properties");
            FP_ValidateBlockSize(threadsPerBlock, properties.maxThreadsPerBlock);

            FP_CheckCUDA(cudaEventCreate(&startEvent), "CUDA start event creation");
            FP_CheckCUDA(cudaEventCreate(&stopEvent), "CUDA stop event creation");
            result.deviceSetupMilliseconds =
                FP_ElapsedMilliseconds(setupStart, FP_Clock::now());

            const auto allocationStart = FP_Clock::now();
            FP_CheckCUDA(cudaMalloc(reinterpret_cast<void**>(&deviceInputs), hostInputs.size()),
                         "CUDA input allocation");
            FP_CheckCUDA(cudaMalloc(reinterpret_cast<void**>(&deviceLengths),
                                    count * sizeof(unsigned int)),
                         "CUDA length allocation");
            FP_CheckCUDA(cudaMalloc(reinterpret_cast<void**>(&deviceOutputs), hostOutputs.size()),
                         "CUDA output allocation");
            result.deviceAllocationMilliseconds =
                FP_ElapsedMilliseconds(allocationStart, FP_Clock::now());

            const auto h2dStart = FP_Clock::now();
            FP_CheckCUDA(cudaMemcpy(deviceInputs, hostInputs.data(), hostInputs.size(),
                                    cudaMemcpyHostToDevice), "CUDA input transfer");
            FP_CheckCUDA(cudaMemcpy(deviceLengths, hostLengths.data(),
                                    count * sizeof(unsigned int), cudaMemcpyHostToDevice),
                         "CUDA length transfer");
            result.hostToDeviceMilliseconds =
                FP_ElapsedMilliseconds(h2dStart, FP_Clock::now());

            const unsigned int blocks = FP_CalculateGridSize(count, threadsPerBlock);
            FP_CheckCUDA(cudaEventRecord(startEvent), "CUDA start event");
            FP_SHA256Kernel<<<blocks, threadsPerBlock>>>(
                deviceInputs, deviceLengths, deviceOutputs, count, stride);
            FP_CheckCUDA(cudaGetLastError(), "CUDA kernel launch");
            FP_CheckCUDA(cudaEventRecord(stopEvent), "CUDA stop event");
            FP_CheckCUDA(cudaEventSynchronize(stopEvent), "CUDA kernel synchronization");

            float kernelTime = 0.0f;
            FP_CheckCUDA(cudaEventElapsedTime(&kernelTime, startEvent, stopEvent),
                         "CUDA kernel timing");
            result.kernelMilliseconds = kernelTime;

            const auto d2hStart = FP_Clock::now();
            FP_CheckCUDA(cudaMemcpy(hostOutputs.data(), deviceOutputs, hostOutputs.size(),
                                    cudaMemcpyDeviceToHost), "CUDA output transfer");
            result.deviceToHostMilliseconds =
                FP_ElapsedMilliseconds(d2hStart, FP_Clock::now());

            const auto cleanupStart = FP_Clock::now();
            FP_CheckCUDA(cudaEventDestroy(startEvent), "CUDA start event destruction");
            startEvent = nullptr;
            FP_CheckCUDA(cudaEventDestroy(stopEvent), "CUDA stop event destruction");
            stopEvent = nullptr;
            FP_CheckCUDA(cudaFree(deviceInputs), "CUDA input deallocation");
            deviceInputs = nullptr;
            FP_CheckCUDA(cudaFree(deviceLengths), "CUDA length deallocation");
            deviceLengths = nullptr;
            FP_CheckCUDA(cudaFree(deviceOutputs), "CUDA output deallocation");
            deviceOutputs = nullptr;
            result.deviceCleanupMilliseconds =
                FP_ElapsedMilliseconds(cleanupStart, FP_Clock::now());
        }
        catch (...)
        {
            if (startEvent) cudaEventDestroy(startEvent);
            if (stopEvent) cudaEventDestroy(stopEvent);
            if (deviceInputs) cudaFree(deviceInputs);
            if (deviceLengths) cudaFree(deviceLengths);
            if (deviceOutputs) cudaFree(deviceOutputs);
            throw;
        }

        const auto postStart = FP_Clock::now();
        static constexpr char hex[] = "0123456789abcdef";
        result.outputs.reserve(count);
        for (std::size_t i = 0; i < count; ++i)
        {
            std::string digest;
            digest.reserve(64);
            for (int j = 0; j < 32; ++j)
            {
                const unsigned char byte = hostOutputs[i * 32 + j];
                digest.push_back(hex[byte >> 4]);
                digest.push_back(hex[byte & 0x0f]);
            }
            result.outputs.push_back(std::move(digest));
        }
        result.hostPostprocessingMilliseconds =
            FP_ElapsedMilliseconds(postStart, FP_Clock::now());
        result.totalMilliseconds = FP_ElapsedMilliseconds(totalStart, FP_Clock::now());
        return result;
    }

    // ========================================================
    // Optimized CUDA implementation
    // ========================================================

    FP_CUDAResult FP_RunCUDASHA256Optimized(
        const std::vector<std::string>& candidates,
        int threadsPerBlock)
    {
        if (threadsPerBlock <= 0)
            throw std::invalid_argument("Threads per block must be positive.");

        FP_CUDAResult result;
        if (candidates.empty()) return result;

        const auto totalStart = FP_Clock::now();
        const auto preparationStart = FP_Clock::now();

        std::size_t maximumLength = 0;
        FP_ValidateCandidates(candidates, maximumLength);
        const std::size_t stride = std::max<std::size_t>(maximumLength, 1);
        const std::size_t count = candidates.size();

        if (count > std::numeric_limits<std::size_t>::max() / stride ||
            count > std::numeric_limits<std::size_t>::max() / (8 * sizeof(uint32_t)))
            throw std::length_error("Optimized CUDA buffer size exceeds supported range.");

        // Position-major input: [position][candidate].
        // Neighboring threads read neighboring bytes for each message position.
        std::vector<unsigned char> hostInputs(count * stride, 0);
        std::vector<unsigned int> hostLengths(count);
        std::vector<uint32_t> hostOutputWords(count * 8);

        for (std::size_t i = 0; i < count; ++i)
        {
            hostLengths[i] = static_cast<unsigned int>(candidates[i].size());
            for (std::size_t position = 0; position < candidates[i].size(); ++position)
                hostInputs[position * count + i] =
                    static_cast<unsigned char>(candidates[i][position]);
        }

        result.hostPreparationMilliseconds =
            FP_ElapsedMilliseconds(preparationStart, FP_Clock::now());

        unsigned char* deviceInputs = nullptr;
        unsigned int* deviceLengths = nullptr;
        uint32_t* deviceOutputWords = nullptr;
        cudaEvent_t startEvent = nullptr;
        cudaEvent_t stopEvent = nullptr;

        const auto setupStart = FP_Clock::now();
        try
        {
            int deviceCount = 0;
            FP_CheckCUDA(cudaGetDeviceCount(&deviceCount), "CUDA device detection");
            if (deviceCount == 0)
                throw std::runtime_error("No CUDA-compatible GPU was detected.");

            cudaDeviceProp properties{};
            FP_CheckCUDA(cudaGetDeviceProperties(&properties, 0), "CUDA device properties");
            FP_ValidateBlockSize(threadsPerBlock, properties.maxThreadsPerBlock);

            FP_CheckCUDA(cudaEventCreate(&startEvent), "CUDA start event creation");
            FP_CheckCUDA(cudaEventCreate(&stopEvent), "CUDA stop event creation");
            result.deviceSetupMilliseconds =
                FP_ElapsedMilliseconds(setupStart, FP_Clock::now());

            const auto allocationStart = FP_Clock::now();
            FP_CheckCUDA(cudaMalloc(reinterpret_cast<void**>(&deviceInputs), hostInputs.size()),
                         "Optimized CUDA input allocation");
            FP_CheckCUDA(cudaMalloc(reinterpret_cast<void**>(&deviceLengths),
                                    count * sizeof(unsigned int)),
                         "Optimized CUDA length allocation");
            FP_CheckCUDA(cudaMalloc(reinterpret_cast<void**>(&deviceOutputWords),
                                    count * 8 * sizeof(uint32_t)),
                         "Optimized CUDA output allocation");
            result.deviceAllocationMilliseconds =
                FP_ElapsedMilliseconds(allocationStart, FP_Clock::now());

            const auto h2dStart = FP_Clock::now();
            FP_CheckCUDA(cudaMemcpy(deviceInputs, hostInputs.data(), hostInputs.size(),
                                    cudaMemcpyHostToDevice),
                         "Optimized CUDA input transfer");
            FP_CheckCUDA(cudaMemcpy(deviceLengths, hostLengths.data(),
                                    count * sizeof(unsigned int), cudaMemcpyHostToDevice),
                         "Optimized CUDA length transfer");
            result.hostToDeviceMilliseconds =
                FP_ElapsedMilliseconds(h2dStart, FP_Clock::now());

            const unsigned int blocks = FP_CalculateGridSize(count, threadsPerBlock);
            FP_CheckCUDA(cudaEventRecord(startEvent), "Optimized CUDA start event");
            FP_SHA256KernelOptimized<<<blocks, threadsPerBlock>>>(
                deviceInputs, deviceLengths, deviceOutputWords, count);
            FP_CheckCUDA(cudaGetLastError(), "Optimized CUDA kernel launch");
            FP_CheckCUDA(cudaEventRecord(stopEvent), "Optimized CUDA stop event");
            FP_CheckCUDA(cudaEventSynchronize(stopEvent), "Optimized CUDA kernel synchronization");

            float kernelTime = 0.0f;
            FP_CheckCUDA(cudaEventElapsedTime(&kernelTime, startEvent, stopEvent),
                         "Optimized CUDA kernel timing");
            result.kernelMilliseconds = kernelTime;

            const auto d2hStart = FP_Clock::now();
            FP_CheckCUDA(cudaMemcpy(hostOutputWords.data(), deviceOutputWords,
                                    hostOutputWords.size() * sizeof(uint32_t),
                                    cudaMemcpyDeviceToHost),
                         "Optimized CUDA output transfer");
            result.deviceToHostMilliseconds =
                FP_ElapsedMilliseconds(d2hStart, FP_Clock::now());

            const auto cleanupStart = FP_Clock::now();
            FP_CheckCUDA(cudaEventDestroy(startEvent), "Optimized CUDA start event destruction");
            startEvent = nullptr;
            FP_CheckCUDA(cudaEventDestroy(stopEvent), "Optimized CUDA stop event destruction");
            stopEvent = nullptr;
            FP_CheckCUDA(cudaFree(deviceInputs), "Optimized CUDA input deallocation");
            deviceInputs = nullptr;
            FP_CheckCUDA(cudaFree(deviceLengths), "Optimized CUDA length deallocation");
            deviceLengths = nullptr;
            FP_CheckCUDA(cudaFree(deviceOutputWords), "Optimized CUDA output deallocation");
            deviceOutputWords = nullptr;
            result.deviceCleanupMilliseconds =
                FP_ElapsedMilliseconds(cleanupStart, FP_Clock::now());
        }
        catch (...)
        {
            if (startEvent) cudaEventDestroy(startEvent);
            if (stopEvent) cudaEventDestroy(stopEvent);
            if (deviceInputs) cudaFree(deviceInputs);
            if (deviceLengths) cudaFree(deviceLengths);
            if (deviceOutputWords) cudaFree(deviceOutputWords);
            throw;
        }

        // Convert word-major digest planes to the hex strings used by verification.
        const auto postStart = FP_Clock::now();
        static constexpr char hex[] = "0123456789abcdef";
        result.outputs.reserve(count);
        for (std::size_t i = 0; i < count; ++i)
        {
            std::string digest;
            digest.reserve(64);
            for (int word = 0; word < 8; ++word)
            {
                const uint32_t value = hostOutputWords[
                    static_cast<std::size_t>(word) * count + i];
                for (int byteIndex = 0; byteIndex < 4; ++byteIndex)
                {
                    const unsigned char byte = static_cast<unsigned char>(
                        value >> (24 - byteIndex * 8));
                    digest.push_back(hex[byte >> 4]);
                    digest.push_back(hex[byte & 0x0f]);
                }
            }
            result.outputs.push_back(std::move(digest));
        }
        result.hostPostprocessingMilliseconds =
            FP_ElapsedMilliseconds(postStart, FP_Clock::now());
        result.totalMilliseconds = FP_ElapsedMilliseconds(totalStart, FP_Clock::now());
        return result;
    }
}
