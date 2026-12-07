
#include "FP_Verification.hpp"

#include <algorithm>

namespace FP
{
    FP_VerificationResult FP_CompareResults(
        const std::vector<std::string>& reference,
        const std::vector<std::string>& actual
    )
    {
        FP_VerificationResult result;

        result.total = std::max(
            reference.size(),
            actual.size()
        );

        for (std::size_t i = 0; i < result.total; i++)
        {
            if (i < reference.size() &&
                i < actual.size() &&
                reference[i] == actual[i])
            {
                result.matching++;
            }
            else
            {
                result.mismatching++;
            }
        }

        if (result.total == 0)
        {
            result.accuracyPercent = 100.0;
        }
        else
        {
            result.accuracyPercent =
                static_cast<double>(result.matching) /
                result.total * 100.0;
        }

        result.passed =
            reference.size() == actual.size() &&
            result.mismatching == 0;

        return result;
    }
}
