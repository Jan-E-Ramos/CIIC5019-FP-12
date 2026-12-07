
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

        const std::string csvPath =
            "results/FP_results.csv";

        FP::FP_InitializeBenchmarkCSV(csvPath);

        // ========================================
        // Process each candidate count
        // ========================================

        for (const std::size_t candidateCount : problemSizes)
        {
            std::cout
                << "\n########################################\n"
                << " CANDIDATE COUNT: "
                << candidateCount
                << "\n########################################\n";

            const auto candidates =
                FP::FP_GenerateCandidates(
                    candidateCount,
                    candidateLength,
                    12345
                );

            // ====================================
            // Sequential reference
            // ====================================

            std::cout
                << "\n--- Sequential SHA-256 ---\n";

            // Generate reference outputs.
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
            // OpenMP benchmark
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

                const double efficiency =
                    speedup / threads;

                const double throughput =
                    candidateCount * 1000.0 /
                    benchmark.medianMilliseconds;

                std::cout
                    << "\nThreads: " << threads
                    << "\nMedian runtime: "
                    << benchmark.medianMilliseconds
                    << " ms\nSpeedup: "
                    << speedup
                    << "x\nEfficiency: "
                    << efficiency * 100.0
                    << "%\nThroughput: "
                    << throughput
                    << " candidates/second\nCorrectness: PASSED\n";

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
            // CUDA benchmark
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
                    << "\nBlock size: " << blockSize
                    << "\nMedian total runtime: "
                    << benchmark.medianMilliseconds
                    << " ms\nMedian kernel runtime: "
                    << benchmark.medianKernelMilliseconds
                    << " ms\nEnd-to-end speedup: "
                    << speedup
                    << "x\nThroughput: "
                    << throughput
                    << " candidates/second\nCorrectness: PASSED\n";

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
