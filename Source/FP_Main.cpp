
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <stdexcept>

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

        // SHA-256 configurations
        const std::vector<std::size_t> problemSizes =
        {
            10000,
            50000
        };

        const std::vector<int> threadConfigurations =
        {
            1, 2, 4, 8, 16
        };

        const std::vector<int> cudaBlockSizes =
        {
            128, 256, 512
        };

        // CSV output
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

            // Generate deterministic candidates
            const auto candidates =
                FP::FP_GenerateCandidates(
                    candidateCount,
                    candidateLength,
                    12345
                );

            // ====================================
            // Sequential SHA-256
            // ====================================

            std::cout
                << "\n--- Sequential SHA-256 ---\n";

            // Generate reference outputs
            const auto reference =
                FP::FP_RunSequentialSHA256(candidates);

            // Perform warm-up and seven measured runs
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

            const double sequentialSpeedup = 1.0;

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
                sequentialSpeedup,
                -1.0,
                true
            );

            // ====================================
            // OpenMP SHA-256
            // ====================================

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

                // Efficiency is not meaningful for one thread.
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

            // ====================================
            // CUDA SHA-256
            // ====================================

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
            << " SCRYPT EXPERIMENTS\n"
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

        FP::FP_ScryptParameters scryptParameters;

        std::cout
            << "scrypt N: "
            << scryptParameters.costN << "\n";

        std::cout
            << "scrypt r: "
            << scryptParameters.blockSizeR << "\n";

        std::cout
            << "scrypt p: "
            << scryptParameters.parallelizationP << "\n";

        std::cout
            << "Maximum memory per operation: "
            << scryptParameters.maxMemoryBytes
            << " bytes\n";

        for (const std::size_t candidateCount :
             scryptProblemSizes)
        {
            std::cout
                << "\n########################################\n"
                << " SCRYPT CANDIDATES: "
                << candidateCount
                << "\n########################################\n";

            const auto candidates =
                FP::FP_GenerateCandidates(
                    candidateCount,
                    candidateLength,
                    54321
                );

            // ====================================
            // Sequential scrypt
            // ====================================

            std::cout
                << "\n--- Sequential scrypt ---\n";

            // Generate reference outputs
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

            const double sequentialThroughput =
                candidateCount * 1000.0 /
                sequential.medianMilliseconds;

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

            // ====================================
            // OpenMP scrypt
            // ====================================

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
