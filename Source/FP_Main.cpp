
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <stdexcept>
#include <cstdint>

#include "FP_Candidates.hpp"
#include "FP_Sequential.hpp"
#include "FP_OpenMP.hpp"
#include "FP_CUDA.hpp"
#include "FP_Verification.hpp"
#include "FP_Benchmark.hpp"
#include "FP_Scrypt.hpp"

int main()
{
    try
    {
        std::cout << std::fixed << std::setprecision(3);

        std::cout
            << "========================================\n"
            << " FP Password Hash Benchmark\n"
            << " Experimental Benchmark System\n"
            << "========================================\n\n";

        constexpr std::size_t candidateLength = 16;
        constexpr int repetitions = 7;

        // ========================================
        // SHA-256 CONFIGURATIONS
        // ========================================

        const std::vector<std::size_t> problemSizes =
        {
            10000, 50000, 100000, 250000
        };

        const std::vector<int> threadConfigurations =
        {
            1, 2, 4, 8, 16
        };

        const std::vector<int> cudaBlockSizes =
        {
            128, 256, 512
        };

        // ========================================
        // CSV OUTPUT
        // ========================================

        const std::string csvPath =
            "results/FP_results.csv";

        FP::FP_InitializeBenchmarkCSV(csvPath);

        // ========================================
        // SHA-256 EXPERIMENTS
        // ========================================

        for (const std::size_t candidateCount : problemSizes)
        {
            std::cout
                << "\n########################################\n"
                << " SHA-256 CANDIDATES: "
                << candidateCount
                << "\n########################################\n";

            const auto candidates =
                FP::FP_GenerateCandidates(
                    candidateCount,
                    candidateLength,
                    12345
                );

            // ------------------------------------
            // Sequential SHA-256
            // ------------------------------------

            std::cout
                << "\n--- Sequential SHA-256 ---\n";

            const auto reference =
                FP::FP_RunSequentialSHA256(candidates);

            const auto sequential =
                FP::FP_RunRepeatedBenchmark(
                    [&]()
                    {
                        const auto result =
                            FP::FP_RunSequentialSHA256(
                                candidates
                            );

                        const auto check =
                            FP::FP_CompareResults(
                                reference.outputs,
                                result.outputs
                            );

                        if (!check.passed)
                        {
                            throw std::runtime_error(
                                "Sequential SHA-256 verification failed."
                            );
                        }

                        return FP::FP_BenchmarkMeasurement
                        {
                            result.elapsedMilliseconds,
                            0.0
                        };
                    },
                    repetitions
                );

            const double sequentialThroughput =
                candidateCount * 1000.0 /
                sequential.medianMilliseconds;

            std::cout
                << "Median runtime: "
                << sequential.medianMilliseconds
                << " ms\n";

            std::cout
                << "Minimum runtime: "
                << sequential.minimumMilliseconds
                << " ms\n";

            std::cout
                << "Maximum runtime: "
                << sequential.maximumMilliseconds
                << " ms\n";

            std::cout
                << "Throughput: "
                << sequentialThroughput
                << " candidates/second\n";

            FP::FP_AppendBenchmarkCSV(
                csvPath,
                "SHA-256",
                "Sequential",
                candidateCount,
                candidateLength,
                1,
                0,
                sequential,
                1.0,
                -1.0,
                true
            );

            // ------------------------------------
            // OpenMP SHA-256
            // ------------------------------------

            std::cout
                << "\n--- OpenMP SHA-256 ---\n";

            for (const int threads : threadConfigurations)
            {
                const auto benchmark =
                    FP::FP_RunRepeatedBenchmark(
                        [&]()
                        {
                            const auto result =
                                FP::FP_RunOpenMPSHA256(
                                    candidates,
                                    threads
                                );

                            const auto check =
                                FP::FP_CompareResults(
                                    reference.outputs,
                                    result.outputs
                                );

                            if (!check.passed)
                            {
                                throw std::runtime_error(
                                    "OpenMP SHA-256 verification failed."
                                );
                            }

                            return FP::FP_BenchmarkMeasurement
                            {
                                result.elapsedMilliseconds,
                                0.0
                            };
                        },
                        repetitions
                    );

                const double speedup =
                    sequential.medianMilliseconds /
                    benchmark.medianMilliseconds;

                const double efficiency =
                    threads > 1
                    ? speedup / threads
                    : -1.0;

                const double throughput =
                    candidateCount * 1000.0 /
                    benchmark.medianMilliseconds;

                std::cout
                    << "\nThreads: "
                    << threads << "\n";

                std::cout
                    << "Median runtime: "
                    << benchmark.medianMilliseconds
                    << " ms\n";

                std::cout
                    << "Speedup: "
                    << speedup << "x\n";

                if (threads > 1)
                {
                    std::cout
                        << "Efficiency: "
                        << efficiency * 100.0
                        << "%\n";
                }
                else
                {
                    std::cout
                        << "Efficiency: N/A (one thread)\n";
                }

                std::cout
                    << "Throughput: "
                    << throughput
                    << " candidates/second\n";

                std::cout
                    << "Correctness: PASSED\n";

                FP::FP_AppendBenchmarkCSV(
                    csvPath,
                    "SHA-256",
                    "OpenMP",
                    candidateCount,
                    candidateLength,
                    threads,
                    0,
                    benchmark,
                    speedup,
                    efficiency,
                    true
                );
            }

            // ------------------------------------
            // CUDA SHA-256
            // ------------------------------------

            std::cout
                << "\n--- CUDA SHA-256 ---\n";

            for (const int blockSize : cudaBlockSizes)
            {
                const auto benchmark =
                    FP::FP_RunRepeatedBenchmark(
                        [&]()
                        {
                            const auto result =
                                FP::FP_RunCUDASHA256(
                                    candidates,
                                    blockSize
                                );

                            const auto check =
                                FP::FP_CompareResults(
                                    reference.outputs,
                                    result.outputs
                                );

                            if (!check.passed)
                            {
                                throw std::runtime_error(
                                    "CUDA SHA-256 verification failed."
                                );
                            }

                            return FP::FP_BenchmarkMeasurement
                            {
                                result.totalMilliseconds,
                                result.kernelMilliseconds
                            };
                        },
                        repetitions
                    );

                const double speedup =
                    sequential.medianMilliseconds /
                    benchmark.medianMilliseconds;

                const double throughput =
                    candidateCount * 1000.0 /
                    benchmark.medianMilliseconds;

                std::cout
                    << "\nBlock size: "
                    << blockSize << "\n";

                std::cout
                    << "Median total runtime: "
                    << benchmark.medianMilliseconds
                    << " ms\n";

                std::cout
                    << "Median kernel runtime: "
                    << benchmark.medianKernelMilliseconds
                    << " ms\n";

                std::cout
                    << "End-to-end speedup: "
                    << speedup << "x\n";

                std::cout
                    << "Throughput: "
                    << throughput
                    << " candidates/second\n";

                std::cout
                    << "Correctness: PASSED\n";

                FP::FP_AppendBenchmarkCSV(
                    csvPath,
                    "SHA-256",
                    "CUDA",
                    candidateCount,
                    candidateLength,
                    1,
                    blockSize,
                    benchmark,
                    speedup,
                    -1.0,
                    true
                );
            }
        }

        // ========================================
        // SCRYPT EXPERIMENTS
        // ========================================

        std::cout
            << "\n\n########################################\n"
            << " SCRYPT PARAMETER EXPERIMENTS\n"
            << "########################################\n";

        const std::vector<std::size_t> scryptProblemSizes =
        {
            25,
            50
        };

        const std::vector<int> scryptThreadConfigurations =
        {
            1, 2, 4, 8
        };

        // Compare two computational cost parameters.
        const std::vector<std::uint64_t> scryptCosts =
        {
            16384,
            32768
        };

        // Generate the same candidates for both N values.
        for (const std::size_t candidateCount :
             scryptProblemSizes)
        {
            const auto candidates =
                FP::FP_GenerateCandidates(
                    candidateCount,
                    candidateLength,
                    54321
                );

            std::cout
                << "\n########################################\n"
                << " SCRYPT CANDIDATES: "
                << candidateCount
                << "\n########################################\n";

            // ====================================
            // Test each scrypt cost parameter
            // ====================================

            for (const std::uint64_t costN : scryptCosts)
            {
                FP::FP_ScryptParameters scryptParameters;

                scryptParameters.costN = costN;
                scryptParameters.blockSizeR = 8;
                scryptParameters.parallelizationP = 1;
                scryptParameters.maxMemoryBytes =
                    64ULL * 1024 * 1024;
                scryptParameters.outputLength = 32;

                std::cout
                    << "\n========================================\n"
                    << " SCRYPT CONFIGURATION\n"
                    << " N: " << scryptParameters.costN
                    << "\n r: " << scryptParameters.blockSizeR
                    << "\n p: " << scryptParameters.parallelizationP
                    << "\n Maximum memory: "
                    << scryptParameters.maxMemoryBytes
                    << " bytes\n"
                    << "========================================\n";

                // --------------------------------
                // Sequential scrypt
                // --------------------------------

                std::cout
                    << "\n--- Sequential scrypt ---\n";

                const auto reference =
                    FP::FP_RunSequentialScrypt(
                        candidates,
                        scryptParameters
                    );

                const auto sequential =
                    FP::FP_RunRepeatedBenchmark(
                        [&]()
                        {
                            const auto result =
                                FP::FP_RunSequentialScrypt(
                                    candidates,
                                    scryptParameters
                                );

                            const auto check =
                                FP::FP_CompareResults(
                                    reference.outputs,
                                    result.outputs
                                );

                            if (!check.passed)
                            {
                                throw std::runtime_error(
                                    "Sequential scrypt verification failed."
                                );
                            }

                            return FP::FP_BenchmarkMeasurement
                            {
                                result.elapsedMilliseconds,
                                0.0
                            };
                        },
                        repetitions
                    );

                const double sequentialThroughput =
                    candidateCount * 1000.0 /
                    sequential.medianMilliseconds;

                std::cout
                    << "Median runtime: "
                    << sequential.medianMilliseconds
                    << " ms\n";

                std::cout
                    << "Minimum runtime: "
                    << sequential.minimumMilliseconds
                    << " ms\n";

                std::cout
                    << "Maximum runtime: "
                    << sequential.maximumMilliseconds
                    << " ms\n";

                std::cout
                    << "Throughput: "
                    << sequentialThroughput
                    << " candidates/second\n";

                FP::FP_AppendBenchmarkCSV(
                    csvPath,
                    "scrypt",
                    "Sequential",
                    candidateCount,
                    candidateLength,
                    1,
                    0,
                    sequential,
                    1.0,
                    -1.0,
                    true,
                    scryptParameters.costN,
                    scryptParameters.blockSizeR,
                    scryptParameters.parallelizationP,
                    scryptParameters.maxMemoryBytes
                );

                // --------------------------------
                // OpenMP scrypt
                // --------------------------------

                std::cout
                    << "\n--- OpenMP scrypt ---\n";

                for (const int threads :
                     scryptThreadConfigurations)
                {
                    const auto benchmark =
                        FP::FP_RunRepeatedBenchmark(
                            [&]()
                            {
                                const auto result =
                                    FP::FP_RunOpenMPScrypt(
                                        candidates,
                                        scryptParameters,
                                        threads
                                    );

                                const auto check =
                                    FP::FP_CompareResults(
                                        reference.outputs,
                                        result.outputs
                                    );

                                if (!check.passed)
                                {
                                    throw std::runtime_error(
                                        "OpenMP scrypt verification failed."
                                    );
                                }

                                return FP::FP_BenchmarkMeasurement
                                {
                                    result.elapsedMilliseconds,
                                    0.0
                                };
                            },
                            repetitions
                        );

                    const double speedup =
                        sequential.medianMilliseconds /
                        benchmark.medianMilliseconds;

                    const double efficiency =
                        threads > 1
                        ? speedup / threads
                        : -1.0;

                    const double throughput =
                        candidateCount * 1000.0 /
                        benchmark.medianMilliseconds;

                    std::cout
                        << "\nThreads: "
                        << threads << "\n";

                    std::cout
                        << "Median runtime: "
                        << benchmark.medianMilliseconds
                        << " ms\n";

                    std::cout
                        << "Speedup: "
                        << speedup << "x\n";

                    if (threads > 1)
                    {
                        std::cout
                            << "Efficiency: "
                            << efficiency * 100.0
                            << "%\n";
                    }
                    else
                    {
                        std::cout
                            << "Efficiency: N/A (one thread)\n";
                    }

                    std::cout
                        << "Throughput: "
                        << throughput
                        << " candidates/second\n";

                    std::cout
                        << "Correctness: PASSED\n";

                    FP::FP_AppendBenchmarkCSV(
                        csvPath,
                        "scrypt",
                        "OpenMP",
                        candidateCount,
                        candidateLength,
                        threads,
                        0,
                        benchmark,
                        speedup,
                        efficiency,
                        true,
                        scryptParameters.costN,
                        scryptParameters.blockSizeR,
                        scryptParameters.parallelizationP,
                        scryptParameters.maxMemoryBytes
                    );
                }
            }
        }

        // ========================================
        // FINAL RESULTS
        // ========================================

        std::cout
            << "\n========================================\n"
            << " BENCHMARKING COMPLETED\n"
            << "========================================\n";

        std::cout
            << "Results saved to: "
            << csvPath << "\n";
    }
    catch (const std::exception& error)
    {
        std::cerr
            << "\nBENCHMARK ERROR: "
            << error.what() << "\n";

        return 1;
    }

    return 0;
}
