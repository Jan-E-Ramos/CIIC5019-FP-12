
#include "FP_Candidates.hpp"

#include <random>
#include <stdexcept>

namespace FP
{
    std::vector<std::string> FP_GenerateCandidates(
        std::size_t count,
        std::size_t length,
        std::uint64_t seed
    )
    {
        if (length == 0)
        {
            throw std::invalid_argument(
                "Candidate length cannot be zero."
            );
        }

        constexpr char alphabet[] =
            "abcdefghijklmnopqrstuvwxyz"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "0123456789";

        constexpr std::size_t alphabetSize =
            sizeof(alphabet) - 1;

        std::mt19937_64 generator(seed);

        std::uniform_int_distribution<std::size_t> distribution(
            0, alphabetSize - 1
        );

        std::vector<std::string> candidates;
        candidates.reserve(count);

        for (std::size_t i = 0; i < count; i++)
        {
            std::string candidate(length, ' ');

            for (char& character : candidate)
            {
                character = alphabet[distribution(generator)];
            }

            candidates.push_back(std::move(candidate));
        }

        return candidates;
    }
}
