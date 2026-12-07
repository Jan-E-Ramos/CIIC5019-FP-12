
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace FP
{
    struct FP_ScryptParameters
    {
        std::uint64_t costN = 16384;
        std::uint64_t blockSizeR = 8;
        std::uint64_t parallelizationP = 1;

        std::uint64_t maxMemoryBytes =
            64ULL * 1024 * 1024;

        std::size_t outputLength = 32;
    };

    std::string FP_ComputeScrypt(
        const std::string& candidate,
        const FP_ScryptParameters& parameters = {}
    );
}
