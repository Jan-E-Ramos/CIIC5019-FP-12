
#pragma once

#include <openssl/evp.h>
#include <string>

namespace FP
{
    class FP_SHA256Context
    {
    private:
        EVP_MD_CTX* context_;

    public:
        FP_SHA256Context();

        ~FP_SHA256Context();

        FP_SHA256Context(
            const FP_SHA256Context&
        ) = delete;

        FP_SHA256Context& operator=(
            const FP_SHA256Context&
        ) = delete;

        std::string Compute(
            const std::string& input
        );
    };

    std::string FP_ComputeSHA256(
        const std::string& input
    );
}
