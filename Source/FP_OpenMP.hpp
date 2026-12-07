
#pragma once

#include <string>
#include <vector>

#include "FP_Scrypt.hpp"

namespace FP
{
    struct FP_OpenMPResult
    {
        std::vector<std::string> outputs;

        double elapsedMilliseconds = 0.0;

        int threadsUsed = 0;
    };

    FP_OpenMPResult FP_RunOpenMPSHA256(
        const std::vector<std::string>& candidates,
        int threadCount
    );

    FP_OpenMPResult FP_RunOpenMPScrypt(
        const std::vector<std::string>& candidates,
        const FP_ScryptParameters& parameters,
        int threadCount
    );
}
