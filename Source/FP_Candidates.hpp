
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace FP
{
    std::vector<std::string> FP_GenerateCandidates(
        std::size_t count,
        std::size_t length = 16,
        std::uint64_t seed = 12345
    );
}
