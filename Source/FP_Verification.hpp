
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace FP
{
    struct FP_VerificationResult
    {
        std::size_t total = 0;
        std::size_t matching = 0;
        std::size_t mismatching = 0;

        double accuracyPercent = 0.0;

        bool passed = false;
    };

    FP_VerificationResult FP_CompareResults(
        const std::vector<std::string>& reference,
        const std::vector<std::string>& actual
    );
}
