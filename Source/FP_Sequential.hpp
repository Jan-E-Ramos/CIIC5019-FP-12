
#pragma once

#include <string>
#include <vector>

#include "FP_Scrypt.hpp"

namespace FP
{
    struct FP_SequentialResult
    {
        std::vector<std::string> outputs;

        double elapsedMilliseconds = 0.0;
    };

    FP_SequentialResult FP_RunSequentialSHA256(
        const std::vector<std::string>& candidates
    );

    FP_SequentialResult FP_RunSequentialScrypt(
        const std::vector<std::string>& candidates,
        const FP_ScryptParameters& parameters = {}
    );
}
