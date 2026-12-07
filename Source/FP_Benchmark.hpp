
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace FP
{
    struct FP_BenchmarkMeasurement
    {
        double runtimeMilliseconds = 0.0;
        double kernelMilliseconds = 0.0;
    };

    struct FP_BenchmarkSummary
    {
        std::vector<FP_BenchmarkMeasurement> samples;

        double medianMilliseconds = 0.0;
        double minimumMilliseconds = 0.0;
        double maximumMilliseconds = 0.0;

        double medianKernelMilliseconds = 0.0;
    };

    FP_BenchmarkSummary FP_RunRepeatedBenchmark(
        const std::function<FP_BenchmarkMeasurement()>& operation,
        int repetitions = 7
    );

    void FP_InitializeBenchmarkCSV(
        const std::string& filePath
    );

    void FP_AppendBenchmarkCSV(
        const std::string& filePath,
        const std::string& algorithm,
        const std::string& implementation,
        std::size_t candidateCount,
        std::size_t candidateLength,
        int cpuThreads,
        int blockSize,
        const FP_BenchmarkSummary& summary,
        double speedup,
        double efficiency,
        bool correct,
        std::uint64_t kdfN = 0,
        std::uint64_t kdfR = 0,
        std::uint64_t kdfP = 0,
        std::uint64_t maxMemoryBytes = 0
    );
}
