
#include "FP_OpenMP.hpp"

#include "FP_SHA256.hpp"
#include "FP_Scrypt.hpp"

#include <omp.h>

#include <chrono>
#include <exception>
#include <stdexcept>
#include <vector>
#include <memory>

namespace FP
{

    FP_OpenMPResult FP_RunOpenMPSHA256(
        const std::vector<std::string>& candidates,
        int threadCount
    )
    {
        if (threadCount <= 0)
        {
            throw std::invalid_argument(
                "Thread count must be positive."
            );
        }

        FP_OpenMPResult result;

        result.outputs.resize(candidates.size());
        result.threadsUsed = threadCount;

        if (candidates.empty())
            return result;

        // Create one independent context per worker.
        std::vector<std::unique_ptr<FP_SHA256Context>> contexts;

        contexts.reserve(threadCount);

        for (int i = 0; i < threadCount; i++)
        {
            contexts.push_back(
                std::make_unique<FP_SHA256Context>()
            );
        }

        std::vector<std::exception_ptr> errors(
            candidates.size()
        );

        const auto start = std::chrono::steady_clock::now();

        #pragma omp parallel num_threads(threadCount)
        {
            const int threadId = omp_get_thread_num();

            FP_SHA256Context& context =
                *contexts[threadId];

            #pragma omp master
            result.threadsUsed = omp_get_num_threads();

            #pragma omp for schedule(static)
            for (long long i = 0;
                i < static_cast<long long>(candidates.size());
                i++)
            {
                try
                {
                    result.outputs[i] =
                        context.Compute(candidates[i]);
                }
                catch (...)
                {
                    errors[i] = std::current_exception();
                }
            }
        }

        const auto end = std::chrono::steady_clock::now();

        result.elapsedMilliseconds =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

        for (const auto& error : errors)
        {
            if (error)
                std::rethrow_exception(error);
        }

        return result;
    }



    FP_OpenMPResult FP_RunOpenMPScrypt(
        const std::vector<std::string>& candidates,
        const FP_ScryptParameters& parameters,
        int threadCount
    )
    {
        if (threadCount <= 0)
        {
            throw std::invalid_argument(
                "Thread count must be positive."
            );
        }

        FP_OpenMPResult result;

        result.outputs.resize(candidates.size());
        result.threadsUsed = threadCount;

        if (candidates.empty())
            return result;

        std::vector<std::exception_ptr> errors(
            candidates.size()
        );

        const auto start = std::chrono::steady_clock::now();

        #pragma omp parallel for schedule(static) num_threads(threadCount)
        for (long long i = 0;
             i < static_cast<long long>(candidates.size());
             i++)
        {
            try
            {
                result.outputs[i] =
                    FP_ComputeScrypt(
                        candidates[i],
                        parameters
                    );
            }
            catch (...)
            {
                errors[i] = std::current_exception();
            }
        }

        const auto end = std::chrono::steady_clock::now();

        result.elapsedMilliseconds =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

        for (const auto& error : errors)
        {
            if (error)
                std::rethrow_exception(error);
        }

        return result;
    }
}
