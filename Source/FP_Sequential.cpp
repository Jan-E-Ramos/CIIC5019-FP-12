
#include "FP_Sequential.hpp"

#include "FP_SHA256.hpp"
#include "FP_Scrypt.hpp"

#include <chrono>

namespace FP
{

    FP_SequentialResult FP_RunSequentialSHA256(
        const std::vector<std::string>& candidates
    )
    {
        FP_SequentialResult result;

        result.outputs.reserve(candidates.size());

        // Reuse one SHA-256 context.
        FP_SHA256Context context;

        const auto start = std::chrono::steady_clock::now();

        for (const auto& candidate : candidates)
        {
            result.outputs.push_back(
                context.Compute(candidate)
            );
        }

        const auto end = std::chrono::steady_clock::now();

        result.elapsedMilliseconds =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

        return result;
    }


    FP_SequentialResult FP_RunSequentialScrypt(
        const std::vector<std::string>& candidates,
        const FP_ScryptParameters& parameters
    )
    {
        FP_SequentialResult result;

        result.outputs.reserve(candidates.size());

        const auto start = std::chrono::steady_clock::now();

        for (const auto& candidate : candidates)
        {
            result.outputs.push_back(
                FP_ComputeScrypt(candidate, parameters)
            );
        }

        const auto end = std::chrono::steady_clock::now();

        result.elapsedMilliseconds =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

        return result;
    }
}
