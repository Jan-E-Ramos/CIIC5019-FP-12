
#include "FP_SHA256.hpp"

#include <array>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace FP
{
    FP_SHA256Context::FP_SHA256Context()
        : context_(EVP_MD_CTX_new())
    {
        if (!context_)
        {
            throw std::runtime_error(
                "Could not create OpenSSL SHA-256 context."
            );
        }
    }

    FP_SHA256Context::~FP_SHA256Context()
    {
        EVP_MD_CTX_free(context_);
    }

    std::string FP_SHA256Context::Compute(
        const std::string& input
    )
    {
        std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};

        unsigned int digestLength = 0;

        if (EVP_DigestInit_ex(
                context_,
                EVP_sha256(),
                nullptr) != 1)
        {
            throw std::runtime_error(
                "SHA-256 initialization failed."
            );
        }

        if (!input.empty() &&
            EVP_DigestUpdate(
                context_,
                input.data(),
                input.size()) != 1)
        {
            throw std::runtime_error(
                "SHA-256 update failed."
            );
        }

        if (EVP_DigestFinal_ex(
                context_,
                digest.data(),
                &digestLength) != 1)
        {
            throw std::runtime_error(
                "SHA-256 finalization failed."
            );
        }

       static constexpr char hex[] =
        "0123456789abcdef";

            if (digestLength != 32)
            {
                throw std::runtime_error(
                    "Unexpected SHA-256 digest length."
                );
            }

            std::string output(64, '0');

            for (unsigned int i = 0; i < digestLength; i++)
            {
                output[i * 2] = hex[digest[i] >> 4];
                output[i * 2 + 1] = hex[digest[i] & 0x0f];
            }

            return output;
    }

    std::string FP_ComputeSHA256(
        const std::string& input
    )
    {
        FP_SHA256Context context;

        return context.Compute(input);
    }
}
