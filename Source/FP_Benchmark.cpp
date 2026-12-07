
#include "FP_Benchmark.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>

namespace FP
{
    // ========================================
    // Calculate median
    // ========================================

    static double FP_CalculateMedian(
        std::vector<double> values
    )
    {
        if (values.empty())
        {
            return 0.0;
        }

        std::sort(values.begin(), values.end());

        const std::size_t middle =
            values.size() / 2;

        if (values.size() % 2 == 0)
        {
            return (
                values[middle - 1] +
                values[middle]
            ) / 2.0;
        }

        return values[middle];
    }


    // ========================================
    // Repeated benchmark execution
    // ========================================

    FP_BenchmarkSummary FP_RunRepeatedBenchmark(
        const std::function<FP_BenchmarkMeasurement()>& operation,
        int repetitions
    )
    {
        if (!operation)
        {
            throw std::invalid_argument(
                "Benchmark operation is empty."
            );
        }

        if (repetitions <= 0)
        {
            throw std::invalid_argument(
                "Repetitions must be positive."
            );
        }

        // One warm-up execution.
        // Its result is intentionally discarded.
        operation();

        FP_BenchmarkSummary summary;

        std::vector<double> runtimes;
        std::vector<double> kernelRuntimes;

        // Perform measured executions.
        for (int i = 0; i < repetitions; i++)
        {
            const auto measurement = operation();

            summary.samples.push_back(measurement);

            runtimes.push_back(
                measurement.runtimeMilliseconds
            );

            kernelRuntimes.push_back(
                measurement.kernelMilliseconds
            );
        }

        // Calculate median measurements.
        summary.medianMilliseconds =
            FP_CalculateMedian(runtimes);

        summary.medianKernelMilliseconds =
            FP_CalculateMedian(kernelRuntimes);

        // Calculate minimum and maximum.
        summary.minimumMilliseconds =
            *std::min_element(
                runtimes.begin(),
                runtimes.end()
            );

        summary.maximumMilliseconds =
            *std::max_element(
                runtimes.begin(),
                runtimes.end()
            );

        return summary;
    }


    // ========================================
    // Initialize CSV
    // ========================================

    void FP_InitializeBenchmarkCSV(
        const std::string& filePath
    )
    {
        const std::filesystem::path path(filePath);

        // Create results directory if necessary.
        if (!path.parent_path().empty())
        {
            std::filesystem::create_directories(
                path.parent_path()
            );
        }

        // Start a fresh CSV file.
        std::ofstream output(
            filePath,
            std::ios::out | std::ios::trunc
        );

        if (!output)
        {
            throw std::runtime_error(
                "Could not create benchmark CSV."
            );
        }

        output
            << "algorithm,"
            << "implementation,"
            << "candidate_count,"
            << "candidate_length,"
            << "kdf_N,"
            << "kdf_r,"
            << "kdf_p,"
            << "kdf_max_memory_bytes,"
            << "cpu_threads,"
            << "cuda_block_size,"
            << "repetition,"
            << "runtime_ms,"
            << "kernel_ms,"
            << "throughput_candidates_per_second,"
            << "speedup,"
            << "efficiency,"
            << "correct\n";

        if (!output)
        {
            throw std::runtime_error(
                "Error writing CSV header."
            );
        }
    }


    // ========================================
    // Append benchmark results to CSV
    // ========================================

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
        std::uint64_t kdfN,
        std::uint64_t kdfR,
        std::uint64_t kdfP,
        std::uint64_t maxMemoryBytes
    )
    {
        // Create the CSV if it doesn't exist.
        if (!std::filesystem::exists(filePath))
        {
            FP_InitializeBenchmarkCSV(filePath);
        }

        std::ofstream output(
            filePath,
            std::ios::out | std::ios::app
        );

        if (!output)
        {
            throw std::runtime_error(
                "Could not append to benchmark CSV."
            );
        }

        output << std::fixed << std::setprecision(9);

        // Write one row for each measured repetition.
        for (std::size_t i = 0;
             i < summary.samples.size();
             i++)
        {
            const auto& sample = summary.samples[i];

            const double throughput =
                sample.runtimeMilliseconds > 0.0
                ? candidateCount * 1000.0 /
                  sample.runtimeMilliseconds
                : 0.0;

            output
                << algorithm << ","
                << implementation << ","
                << candidateCount << ","
                << candidateLength << ","
                << kdfN << ","
                << kdfR << ","
                << kdfP << ","
                << maxMemoryBytes << ","
                << cpuThreads << ","
                << blockSize << ","
                << (i + 1) << ","
                << sample.runtimeMilliseconds << ","
                << sample.kernelMilliseconds << ","
                << throughput << ",";

            // Empty fields represent unavailable metrics.
            if (speedup >= 0.0)
            {
                output << speedup;
            }

            output << ",";

            if (efficiency >= 0.0)
            {
                output << efficiency;
            }

            output
                << ","
                << (correct ? "true" : "false")
                << "\n";
        }

        if (!output)
        {
            throw std::runtime_error(
                "Error writing benchmark results."
            );
        }
    }
}
