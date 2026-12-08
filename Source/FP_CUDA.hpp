#pragma once

#include <string>
#include <vector>

namespace FP
{
    struct FP_CUDAResult
    {
        std::vector<std::string> outputs;

        // CUDA event timing for the kernel itself.
        double kernelMilliseconds = 0.0;

        // Host wall-clock timings for the other stages.
        double hostPreparationMilliseconds = 0.0;
        double deviceSetupMilliseconds = 0.0;
        double deviceAllocationMilliseconds = 0.0;
        double hostToDeviceMilliseconds = 0.0;
        double deviceToHostMilliseconds = 0.0;
        double hostPostprocessingMilliseconds = 0.0;
        double deviceCleanupMilliseconds = 0.0;

        // End-to-end host wall-clock time for the complete CUDA operation.
        double totalMilliseconds = 0.0;
    };

    FP_CUDAResult FP_RunCUDASHA256(
        const std::vector<std::string>& candidates,
        int threadsPerBlock = 256
    );
}
