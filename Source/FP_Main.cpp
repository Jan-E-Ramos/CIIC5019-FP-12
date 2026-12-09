
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <stdexcept>
#include <cstdint>
#include <limits>
#include <fstream>

#include "FP_Candidates.hpp"
#include "FP_Sequential.hpp"
#include "FP_OpenMP.hpp"
#include "FP_CUDA.hpp"
#include "FP_Verification.hpp"
#include "FP_Benchmark.hpp"
#include "FP_Scrypt.hpp"

namespace
{
    unsigned long long ParsePositiveInteger(
        const char* value,
        const char* label)
    {
        if (value == nullptr || value[0] == '-' || value[0] == '\0')
            throw std::invalid_argument(std::string(label) + " must be a positive integer.");

        const std::string text(value);
        std::size_t parsedCharacters = 0;
        const unsigned long long parsed = std::stoull(text, &parsedCharacters);

        if (parsedCharacters != text.size() || parsed == 0)
            throw std::invalid_argument(std::string(label) + " must be a positive integer.");

        return parsed;
    }

    template <typename VerificationResult>
    void PrintProfileResult(
        const FP::FP_CUDAResult& result,
        const VerificationResult& check)
    {
        if (!check.passed)
            throw std::runtime_error("CUDA profile-mode verification failed.");

        const double accountedMilliseconds =
            result.hostPreparationMilliseconds +
            result.deviceSetupMilliseconds +
            result.deviceAllocationMilliseconds +
            result.hostToDeviceMilliseconds +
            result.kernelMilliseconds +
            result.deviceToHostMilliseconds +
            result.deviceCleanupMilliseconds +
            result.hostPostprocessingMilliseconds;

        const double otherMilliseconds =
            result.totalMilliseconds > accountedMilliseconds
            ? result.totalMilliseconds - accountedMilliseconds
            : 0.0;

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "Correctness: PASSED\n\n";
        std::cout << "CUDA execution time breakdown (milliseconds)\n";
        std::cout << "Host input preparation:  " << result.hostPreparationMilliseconds << " ms\n";
        std::cout << "CUDA device/event setup:  " << result.deviceSetupMilliseconds << " ms\n";
        std::cout << "Device memory allocation: " << result.deviceAllocationMilliseconds << " ms\n";
        std::cout << "Host-to-device transfer:  " << result.hostToDeviceMilliseconds << " ms\n";
        std::cout << "Kernel execution:         " << result.kernelMilliseconds << " ms\n";
        std::cout << "Device-to-host transfer:  " << result.deviceToHostMilliseconds << " ms\n";
        std::cout << "Device cleanup:           " << result.deviceCleanupMilliseconds << " ms\n";
        std::cout << "Host output conversion:   " << result.hostPostprocessingMilliseconds << " ms\n";
        std::cout << "Other/runtime overhead:   " << otherMilliseconds << " ms\n";
        std::cout << "----------------------------------------\n";
        std::cout << "Total CUDA function time: " << result.totalMilliseconds << " ms\n";
        std::cout << "\nNote: transfer, allocation, setup, and host-stage values are host wall-clock measurements. "
                  << "Kernel time is measured with CUDA events.\n";
    }
}

int main(int argc, char* argv[])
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

        // Isolated profiler modes do not initialize or overwrite the CSV.
        const bool profileOriginal =
            argc > 1 && std::string(argv[1]) == "--profile-cuda";
        const bool profileOptimized =
            argc > 1 && std::string(argv[1]) == "--profile-cuda-optimized";

        if (profileOriginal || profileOptimized)
        {
            if (argc > 4)
                throw std::invalid_argument(
                    "Usage: executable [--profile-cuda | --profile-cuda-optimized] "
                    "[candidate-count] [block-size]");

            const unsigned long long countValue = argc >= 3
                ? ParsePositiveInteger(argv[2], "Candidate count")
                : 250000ULL;
            if (countValue > static_cast<unsigned long long>(
                    std::numeric_limits<std::size_t>::max()))
                throw std::invalid_argument("Candidate count exceeds the supported size.");

            const unsigned long long blockValue = argc >= 4
                ? ParsePositiveInteger(argv[3], "CUDA block size")
                : 256ULL;
            if (blockValue != 128 && blockValue != 256 && blockValue != 512)
                throw std::invalid_argument(
                    "For this experiment, CUDA block size must be 128, 256, or 512.");

            const std::size_t count = static_cast<std::size_t>(countValue);
            const int blockSize = static_cast<int>(blockValue);
            const auto candidates = FP::FP_GenerateCandidates(
                count, candidateLength, 12345);

            const auto reference = FP::FP_RunSequentialSHA256(candidates);
            const auto result = profileOptimized
                ? FP::FP_RunCUDASHA256Optimized(candidates, blockSize)
                : FP::FP_RunCUDASHA256(candidates, blockSize);
            const auto check = FP::FP_CompareResults(reference.outputs, result.outputs);

            std::cout
                << "\n========================================\n"
                << (profileOptimized ? " ISOLATED OPTIMIZED CUDA SHA-256 PROFILE\n"
                                     : " ISOLATED CUDA SHA-256 PROFILE\n")
                << "========================================\n"
                << "Candidates: " << count << "\n"
                << "Candidate length: " << candidateLength << "\n"
                << "Threads per block: " << blockSize << "\n"
                << "========================================\n";

            PrintProfileResult(result, check);
            return 0;
        }

        // ========================================
        // WEAK SCALING EXPERIMENT
        // ========================================

        const bool weakScaling =
            argc > 1 && std::string(argv[1]) == "--weak-scaling";

        if (weakScaling)
        {
            if (argc > 2)
                throw std::invalid_argument(
                    "Usage: executable --weak-scaling");

            const std::vector<int> weakThreadConfigurations =
            {
                1, 2, 4, 8, 16
            };

            const std::vector<std::size_t> weakProblemSizes =
            {
                10000, 20000, 40000, 80000, 160000
            };

            const std::string weakCsvPath =
                "results/FP_weak_scaling.csv";

            std::ofstream weakCsv(weakCsvPath, std::ios::trunc);

            if (!weakCsv)
                throw std::runtime_error(
                    "Could not create weak-scaling CSV file: " + weakCsvPath);

            weakCsv
                << "algorithm,implementation,candidate_count,candidate_length,"
                << "threads,repetitions,median_runtime_ms,minimum_runtime_ms,"
                << "maximum_runtime_ms,throughput_candidates_per_second,correct\n";

            std::cout
                << "\n========================================\n"
                << " SHA-256 OPENMP WEAK SCALING EXPERIMENT\n"
                << "========================================\n"
                << "Candidate length: " << candidateLength << "\n"
                << "Warm-up executions: 1 per configuration\n"
                << "Measured repetitions: " << repetitions << "\n"
                << "========================================\n";

            for (std::size_t i = 0;
                 i < weakThreadConfigurations.size();
                 ++i)
            {
                const int threads = weakThreadConfigurations[i];
                const std::size_t candidateCount = weakProblemSizes[i];

                std::cout
                    << "\n----------------------------------------\n"
                    << "Threads: " << threads << "\n"
                    << "Candidates: " << candidateCount << "\n"
                    << "----------------------------------------\n";

                const auto candidates = FP::FP_GenerateCandidates(
                    candidateCount, candidateLength, 12345);

                // Generate the sequential reference for correctness checks.
                const auto reference =
                    FP::FP_RunSequentialSHA256(candidates);

                // Run one warm-up followed by seven measured executions.
                const auto benchmark = FP::FP_RunRepeatedBenchmark(
                    [&]()
                    {
                        const auto result =
                            FP::FP_RunOpenMPSHA256(candidates, threads);

                        const auto check = FP::FP_CompareResults(
                            reference.outputs, result.outputs);

                        if (!check.passed)
                            throw std::runtime_error(
                                "Weak-scaling SHA-256 verification failed.");

                        return FP::FP_BenchmarkMeasurement{
                            result.elapsedMilliseconds, 0.0};
                    },
                    repetitions);

                const double throughput =
                    candidateCount * 1000.0 / benchmark.medianMilliseconds;

                std::cout
                    << "Median runtime: "
                    << benchmark.medianMilliseconds << " ms\n"
                    << "Minimum runtime: "
                    << benchmark.minimumMilliseconds << " ms\n"
                    << "Maximum runtime: "
                    << benchmark.maximumMilliseconds << " ms\n"
                    << "Throughput: "
                    << throughput << " candidates/second\n"
                    << "Correctness: PASSED\n";

                weakCsv
                    << "SHA-256,OpenMP,"
                    << candidateCount << ","
                    << candidateLength << ","
                    << threads << ","
                    << repetitions << ","
                    << benchmark.medianMilliseconds << ","
                    << benchmark.minimumMilliseconds << ","
                    << benchmark.maximumMilliseconds << ","
                    << throughput << ","
                    << "true\n";
            }

            weakCsv.close();

            std::cout
                << "\n========================================\n"
                << " WEAK SCALING EXPERIMENT COMPLETED\n"
                << "========================================\n"
                << "Results saved to: " << weakCsvPath << "\n";

            return 0;
        }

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

        const std::string csvPath = "results/FP_results.csv";
        FP::FP_InitializeBenchmarkCSV(csvPath);

        // ========================================
        // SHA-256 EXPERIMENTS
        // ========================================

        for (const std::size_t candidateCount : problemSizes)
        {
            std::cout
                << "\n########################################\n"
                << " SHA-256 CANDIDATES: " << candidateCount
                << "\n########################################\n";

            const auto candidates = FP::FP_GenerateCandidates(
                candidateCount, candidateLength, 12345);

            // Sequential SHA-256 reference.
            std::cout << "\n--- Sequential SHA-256 ---\n";
            const auto reference = FP::FP_RunSequentialSHA256(candidates);

            const auto sequential = FP::FP_RunRepeatedBenchmark(
                [&]()
                {
                    const auto result = FP::FP_RunSequentialSHA256(candidates);
                    const auto check = FP::FP_CompareResults(reference.outputs, result.outputs);
                    if (!check.passed)
                        throw std::runtime_error("Sequential SHA-256 verification failed.");
                    return FP::FP_BenchmarkMeasurement{result.elapsedMilliseconds, 0.0};
                }, repetitions);

            const double sequentialThroughput =
                candidateCount * 1000.0 / sequential.medianMilliseconds;

            std::cout << "Median runtime: " << sequential.medianMilliseconds << " ms\n";
            std::cout << "Minimum runtime: " << sequential.minimumMilliseconds << " ms\n";
            std::cout << "Maximum runtime: " << sequential.maximumMilliseconds << " ms\n";
            std::cout << "Throughput: " << sequentialThroughput << " candidates/second\n";

            FP::FP_AppendBenchmarkCSV(
                csvPath, "SHA-256", "Sequential", candidateCount,
                candidateLength, 1, 0, sequential, 1.0, -1.0, true);

            // OpenMP SHA-256.
            std::cout << "\n--- OpenMP SHA-256 ---\n";
            for (const int threads : threadConfigurations)
            {
                const auto benchmark = FP::FP_RunRepeatedBenchmark(
                    [&]()
                    {
                        const auto result = FP::FP_RunOpenMPSHA256(candidates, threads);
                        const auto check = FP::FP_CompareResults(reference.outputs, result.outputs);
                        if (!check.passed)
                            throw std::runtime_error("OpenMP SHA-256 verification failed.");
                        return FP::FP_BenchmarkMeasurement{result.elapsedMilliseconds, 0.0};
                    }, repetitions);

                const double speedup = sequential.medianMilliseconds / benchmark.medianMilliseconds;
                const double efficiency = threads > 1 ? speedup / threads : -1.0;
                const double throughput = candidateCount * 1000.0 / benchmark.medianMilliseconds;

                std::cout << "\nThreads: " << threads << "\n";
                std::cout << "Median runtime: " << benchmark.medianMilliseconds << " ms\n";
                std::cout << "Speedup: " << speedup << "x\n";
                if (threads > 1)
                    std::cout << "Efficiency: " << efficiency * 100.0 << "%\n";
                else
                    std::cout << "Efficiency: N/A (one thread)\n";
                std::cout << "Throughput: " << throughput << " candidates/second\n";
                std::cout << "Correctness: PASSED\n";

                FP::FP_AppendBenchmarkCSV(
                    csvPath, "SHA-256", "OpenMP", candidateCount,
                    candidateLength, threads, 0, benchmark,
                    speedup, efficiency, true);
            }

            // Original CUDA SHA-256 baseline.
            std::cout << "\n--- Original CUDA SHA-256 ---\n";
            for (const int blockSize : cudaBlockSizes)
            {
                const auto benchmark = FP::FP_RunRepeatedBenchmark(
                    [&]()
                    {
                        const auto result = FP::FP_RunCUDASHA256(candidates, blockSize);
                        const auto check = FP::FP_CompareResults(reference.outputs, result.outputs);
                        if (!check.passed)
                            throw std::runtime_error("Original CUDA SHA-256 verification failed.");
                        return FP::FP_BenchmarkMeasurement{
                            result.totalMilliseconds, result.kernelMilliseconds};
                    }, repetitions);

                const double speedup = sequential.medianMilliseconds / benchmark.medianMilliseconds;
                const double throughput = candidateCount * 1000.0 / benchmark.medianMilliseconds;

                std::cout << "\nBlock size: " << blockSize << "\n";
                std::cout << "Median total runtime: " << benchmark.medianMilliseconds << " ms\n";
                std::cout << "Median kernel runtime: " << benchmark.medianKernelMilliseconds << " ms\n";
                std::cout << "End-to-end speedup: " << speedup << "x\n";
                std::cout << "Throughput: " << throughput << " candidates/second\n";
                std::cout << "Correctness: PASSED\n";

                FP::FP_AppendBenchmarkCSV(
                    csvPath, "SHA-256", "CUDA", candidateCount,
                    candidateLength, 1, blockSize, benchmark,
                    speedup, -1.0, true);
            }

            // Optimized CUDA SHA-256. Uses the same baseline and configurations.
            std::cout << "\n--- Optimized CUDA SHA-256 ---\n";
            for (const int blockSize : cudaBlockSizes)
            {
                const auto benchmark = FP::FP_RunRepeatedBenchmark(
                    [&]()
                    {
                        const auto result = FP::FP_RunCUDASHA256Optimized(candidates, blockSize);
                        const auto check = FP::FP_CompareResults(reference.outputs, result.outputs);
                        if (!check.passed)
                            throw std::runtime_error("Optimized CUDA SHA-256 verification failed.");
                        return FP::FP_BenchmarkMeasurement{
                            result.totalMilliseconds, result.kernelMilliseconds};
                    }, repetitions);

                const double speedup = sequential.medianMilliseconds / benchmark.medianMilliseconds;
                const double throughput = candidateCount * 1000.0 / benchmark.medianMilliseconds;

                std::cout << "\nBlock size: " << blockSize << "\n";
                std::cout << "Median total runtime: " << benchmark.medianMilliseconds << " ms\n";
                std::cout << "Median kernel runtime: " << benchmark.medianKernelMilliseconds << " ms\n";
                std::cout << "End-to-end speedup: " << speedup << "x\n";
                std::cout << "Throughput: " << throughput << " candidates/second\n";
                std::cout << "Correctness: PASSED\n";

                FP::FP_AppendBenchmarkCSV(
                    csvPath, "SHA-256", "CUDA-Optimized", candidateCount,
                    candidateLength, 1, blockSize, benchmark,
                    speedup, -1.0, true);
            }
        }

        // ========================================
        // SCRYPT EXPERIMENTS (unchanged)
        // ========================================

        std::cout
            << "\n\n########################################\n"
            << " SCRYPT PARAMETER EXPERIMENTS\n"
            << "########################################\n";

        const std::vector<std::size_t> scryptProblemSizes = {25, 50};
        const std::vector<int> scryptThreadConfigurations = {1, 2, 4, 8};
        const std::vector<std::uint64_t> scryptCosts = {16384, 32768};

        for (const std::size_t candidateCount : scryptProblemSizes)
        {
            const auto candidates = FP::FP_GenerateCandidates(
                candidateCount, candidateLength, 54321);

            std::cout
                << "\n########################################\n"
                << " SCRYPT CANDIDATES: " << candidateCount
                << "\n########################################\n";

            for (const std::uint64_t costN : scryptCosts)
            {
                FP::FP_ScryptParameters scryptParameters;
                scryptParameters.costN = costN;
                scryptParameters.blockSizeR = 8;
                scryptParameters.parallelizationP = 1;
                scryptParameters.maxMemoryBytes = 64ULL * 1024 * 1024;
                scryptParameters.outputLength = 32;

                std::cout
                    << "\n========================================\n"
                    << " SCRYPT CONFIGURATION\n"
                    << " N: " << scryptParameters.costN
                    << "\n r: " << scryptParameters.blockSizeR
                    << "\n p: " << scryptParameters.parallelizationP
                    << "\n Maximum memory: " << scryptParameters.maxMemoryBytes
                    << " bytes\n========================================\n";

                std::cout << "\n--- Sequential scrypt ---\n";
                const auto reference = FP::FP_RunSequentialScrypt(candidates, scryptParameters);
                const auto sequential = FP::FP_RunRepeatedBenchmark(
                    [&]()
                    {
                        const auto result = FP::FP_RunSequentialScrypt(candidates, scryptParameters);
                        const auto check = FP::FP_CompareResults(reference.outputs, result.outputs);
                        if (!check.passed)
                            throw std::runtime_error("Sequential scrypt verification failed.");
                        return FP::FP_BenchmarkMeasurement{result.elapsedMilliseconds, 0.0};
                    }, repetitions);

                const double sequentialThroughput =
                    candidateCount * 1000.0 / sequential.medianMilliseconds;
                std::cout << "Median runtime: " << sequential.medianMilliseconds << " ms\n";
                std::cout << "Minimum runtime: " << sequential.minimumMilliseconds << " ms\n";
                std::cout << "Maximum runtime: " << sequential.maximumMilliseconds << " ms\n";
                std::cout << "Throughput: " << sequentialThroughput << " candidates/second\n";

                FP::FP_AppendBenchmarkCSV(
                    csvPath, "scrypt", "Sequential", candidateCount,
                    candidateLength, 1, 0, sequential, 1.0, -1.0, true,
                    scryptParameters.costN, scryptParameters.blockSizeR,
                    scryptParameters.parallelizationP, scryptParameters.maxMemoryBytes);

                std::cout << "\n--- OpenMP scrypt ---\n";
                for (const int threads : scryptThreadConfigurations)
                {
                    const auto benchmark = FP::FP_RunRepeatedBenchmark(
                        [&]()
                        {
                            const auto result = FP::FP_RunOpenMPScrypt(
                                candidates, scryptParameters, threads);
                            const auto check = FP::FP_CompareResults(reference.outputs, result.outputs);
                            if (!check.passed)
                                throw std::runtime_error("OpenMP scrypt verification failed.");
                            return FP::FP_BenchmarkMeasurement{result.elapsedMilliseconds, 0.0};
                        }, repetitions);

                    const double speedup = sequential.medianMilliseconds / benchmark.medianMilliseconds;
                    const double efficiency = threads > 1 ? speedup / threads : -1.0;
                    const double throughput = candidateCount * 1000.0 / benchmark.medianMilliseconds;

                    std::cout << "\nThreads: " << threads << "\n";
                    std::cout << "Median runtime: " << benchmark.medianMilliseconds << " ms\n";
                    std::cout << "Speedup: " << speedup << "x\n";
                    if (threads > 1)
                        std::cout << "Efficiency: " << efficiency * 100.0 << "%\n";
                    else
                        std::cout << "Efficiency: N/A (one thread)\n";
                    std::cout << "Throughput: " << throughput << " candidates/second\n";
                    std::cout << "Correctness: PASSED\n";

                    FP::FP_AppendBenchmarkCSV(
                        csvPath, "scrypt", "OpenMP", candidateCount,
                        candidateLength, threads, 0, benchmark,
                        speedup, efficiency, true,
                        scryptParameters.costN, scryptParameters.blockSizeR,
                        scryptParameters.parallelizationP, scryptParameters.maxMemoryBytes);
                }
            }
        }

        std::cout
            << "\n========================================\n"
            << " BENCHMARKING COMPLETED\n"
            << "========================================\n"
            << "Results saved to: " << csvPath << "\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << "\nBENCHMARK ERROR: " << error.what() << "\n";
        return 1;
    }

    return 0;
}
