
#include "FP_Scrypt.hpp"

#include <openssl/evp.h>
#include <openssl/err.h>

#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace FP
{
    std::string FP_ComputeScrypt(
        const std::string& candidate,
        const FP_ScryptParameters& parameters
    )
    {
        if (parameters.costN < 2 ||
            (parameters.costN & (parameters.costN - 1)) != 0 ||
            parameters.blockSizeR == 0 ||
            parameters.parallelizationP == 0 ||
            parameters.outputLength == 0)
        {
            throw std::invalid_argument(
                "Invalid scrypt parameters."
            );
        }

        // Fixed benchmark-only salt.
        // Used to ensure reproducible experiments.
        static constexpr unsigned char benchmarkSalt[] =
            "FP-Bench-Salt-01";

        std::vector<unsigned char> derivedKey(
            parameters.outputLength
        );

        const int result = EVP_PBE_scrypt(
            candidate.data(),
            candidate.size(),

            benchmarkSalt,
            sizeof(benchmarkSalt) - 1,

            parameters.costN,
            parameters.blockSizeR,
            parameters.parallelizationP,

            parameters.maxMemoryBytes,

            derivedKey.data(),
            derivedKey.size()
        );

        if (result != 1)
        {
            char errorMessage[256] = {};

            const unsigned long errorCode = ERR_get_error();

            if (errorCode != 0)
            {
                ERR_error_string_n(
                    errorCode,
                    errorMessage,
                    sizeof(errorMessage)
                );
            }

            throw std::runtime_error(
                std::string("OpenSSL scrypt failed: ") +
                (errorCode != 0
                    ? errorMessage
                    : "Unknown OpenSSL error.")
            );
        }

        std::ostringstream output;

        output << std::hex << std::setfill('0');

        for (unsigned char byte : derivedKey)
        {
            output << std::setw(2)
                   << static_cast<unsigned int>(byte);
        }

        return output.str();
    }
}
