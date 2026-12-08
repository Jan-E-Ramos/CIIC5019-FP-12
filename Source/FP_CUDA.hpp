#pragma once

#include <string>
#include <vector>

namespace FP
{
    struct FP_CUDAResult
    {
        std::vector<std::string> outputs;

        // Kernel-only time, measured with CUDA events.
        double kernelMilliseconds = 0.0;

        // Host wall-clock measurements for individual stages.
        double hostPreparationMilliseconds = 0.0;
        double deviceSetupMilliseconds = 0.0;
        double deviceAllocationMilliseconds = 0.0;
        double hostToDeviceMilliseconds = 0.0;
        double deviceToHostMilliseconds = 0.0;
        double hostPostprocessingMilliseconds = 0.0;
        double deviceCleanupMilliseconds = 0.0;

        // End-to-end time for the complete function.
        double totalMilliseconds = 0.0;
    };

    // Original candidate-major CUDA implementation. Kept as a baseline.
    FP_CUDAResult FP_RunCUDASHA256(
        const std::vector<std::string>& candidates,
        int threadsPerBlock = 256
    );

    // Optimized implementation:
    // - position-major input layout for coalesced reads;
    // - word-major digest output layout for coalesced writes;
    // - 16-word rolling SHA-256 schedule without 64-word/block arrays.
    FP_CUDAResult FP_RunCUDASHA256Optimized(
        const std::vector<std::string>& candidates,
        int threadsPerBlock = 256
    );
}
