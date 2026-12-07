
#pragma once

#include <string>
#include <vector>

namespace FP
{
    struct FP_CUDAResult
    {
        std::vector<std::string> outputs;

        double kernelMilliseconds = 0.0;
        double totalMilliseconds = 0.0;
    };

    FP_CUDAResult FP_RunCUDASHA256(
        const std::vector<std::string>& candidates,
        int threadsPerBlock = 256
    );
}
