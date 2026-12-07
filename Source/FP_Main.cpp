
#include <iostream>
#include <iomanip>
#include <vector>
#include <exception>

#include "FP_Candidates.hpp"
#include "FP_Sequential.hpp"
#include "FP_OpenMP.hpp"
#include "FP_CUDA.hpp"
#include "FP_Verification.hpp"

int main()
{
    std::cout << "========================================\n";
    std::cout << " FP Password Hash Benchmark\n";
    std::cout << " Sequential vs OpenMP vs CUDA\n";
    std::cout << "========================================\n\n";

    std::cout << std::fixed << std::setprecision(3);

    // ----------------------------------------
    // 1. Generate candidates
    // ----------------------------------------

    constexpr std::size_t candidateCount = 10000;

    const auto candidates =
        FP::FP_GenerateCandidates(
            candidateCount,
            16,
            12345
        );

    std::cout << "Generated candidates: "
              << candidates.size() << "\n";

    std::cout << "Candidate length: 16 characters\n\n";

    // ----------------------------------------
    // 2. Sequential SHA-256 reference
    // ----------------------------------------

    std::cout << "========================================\n";
    std::cout << " SEQUENTIAL SHA-256\n";
    std::cout << "========================================\n";

    const auto sequential =
        FP::FP_RunSequentialSHA256(candidates);

    const double sequentialThroughput =
        sequential.elapsedMilliseconds > 0.0
        ? candidateCount /
          (sequential.elapsedMilliseconds / 1000.0)
        : 0.0;

    std::cout << "Runtime: "
              << sequential.elapsedMilliseconds
              << " ms\n";

    std::cout << "Throughput: "
              << sequentialThroughput
              << " candidates/second\n\n";

    // ----------------------------------------
    // 3. OpenMP SHA-256
    // ----------------------------------------

    std::cout << "========================================\n";
    std::cout << " OPENMP SHA-256\n";
    std::cout << "========================================\n";

    const std::vector<int> threadConfigurations =
        { 1, 2, 4, 8, 16 };

    for (int threads : threadConfigurations)
    {
        const auto parallel =
            FP::FP_RunOpenMPSHA256(
                candidates,
                threads
            );

        const auto verification =
            FP::FP_CompareResults(
                sequential.outputs,
                parallel.outputs
            );

        const double speedup =
            parallel.elapsedMilliseconds > 0.0
            ? sequential.elapsedMilliseconds /
              parallel.elapsedMilliseconds
            : 0.0;

        const double throughput =
            parallel.elapsedMilliseconds > 0.0
            ? candidateCount /
              (parallel.elapsedMilliseconds / 1000.0)
            : 0.0;

        std::cout << "\nThreads: "
                  << threads << "\n";

        std::cout << "Runtime: "
                  << parallel.elapsedMilliseconds
                  << " ms\n";

        std::cout << "Throughput: "
                  << throughput
                  << " candidates/second\n";

        std::cout << "Speedup: "
                  << speedup << "x\n";

        std::cout << "Matching hashes: "
                  << verification.matching
                  << "/" << verification.total << "\n";

        std::cout << "Correctness: "
                  << (verification.passed
                      ? "PASSED" : "FAILED")
                  << "\n";

        if (!verification.passed)
        {
            std::cerr << "OpenMP SHA-256 verification failed!\n";
            return 1;
        }
    }

    // ----------------------------------------
    // 4. CUDA SHA-256
    // ----------------------------------------

    std::cout << "\n========================================\n";
    std::cout << " CUDA SHA-256\n";
    std::cout << "========================================\n";

    try
    {
        constexpr int blockSize = 256;

        const auto cudaResult =
            FP::FP_RunCUDASHA256(
                candidates,
                blockSize
            );

        const auto verification =
            FP::FP_CompareResults(
                sequential.outputs,
                cudaResult.outputs
            );

        const double endToEndSpeedup =
            cudaResult.totalMilliseconds > 0.0
            ? sequential.elapsedMilliseconds /
              cudaResult.totalMilliseconds
            : 0.0;

        const double kernelSpeedup =
            cudaResult.kernelMilliseconds > 0.0
            ? sequential.elapsedMilliseconds /
              cudaResult.kernelMilliseconds
            : 0.0;

        const double throughput =
            cudaResult.totalMilliseconds > 0.0
            ? candidateCount /
              (cudaResult.totalMilliseconds / 1000.0)
            : 0.0;

        std::cout << "Block size: "
                  << blockSize << "\n";

        std::cout << "Kernel runtime: "
                  << cudaResult.kernelMilliseconds
                  << " ms\n";

        std::cout << "Total GPU runtime: "
                  << cudaResult.totalMilliseconds
                  << " ms\n";

        std::cout << "Throughput: "
                  << throughput
                  << " candidates/second\n";

        std::cout << "End-to-end speedup: "
                  << endToEndSpeedup << "x\n";

        std::cout << "Kernel-only speedup indicator: "
                  << kernelSpeedup << "x\n";

        std::cout << "Matching hashes: "
                  << verification.matching
                  << "/" << verification.total << "\n";

        std::cout << "Correctness: "
                  << (verification.passed
                      ? "PASSED" : "FAILED")
                  << "\n";

        if (!verification.passed)
        {
            std::cerr << "CUDA SHA-256 verification failed!\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "CUDA error: "
                  << error.what() << "\n";

        return 1;
    }

    // ----------------------------------------
    // 5. Final result
    // ----------------------------------------

    std::cout << "\n========================================\n";
    std::cout << " ALL SHA-256 IMPLEMENTATIONS PASSED\n";
    std::cout << "========================================\n";

    return 0;
}
