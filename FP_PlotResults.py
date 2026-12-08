
import csv
import statistics
import sys

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

CSV_PATH = PROJECT_DIR / "results" / "FP_results.csv"

OUTPUT_DIR = PROJECT_DIR / "results" / "graphs"

EXPECTED_REPETITIONS = 7


# ============================================================
# Load benchmark data
# ============================================================

def load_results(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Benchmark CSV not found: {file_path}"
        )

    required_columns = {
        "algorithm",
        "implementation",
        "candidate_count",
        "candidate_length",
        "cpu_threads",
        "cuda_block_size",
        "repetition",
        "runtime_ms",
        "kernel_ms",
        "correct"
    }

    rows = []

    with open(
        file_path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("CSV has no header.")

        missing = required_columns - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"Missing CSV columns: {sorted(missing)}"
            )

        for line_number, row in enumerate(reader, start=2):

            try:
                row["algorithm"] = row["algorithm"].strip()

                row["implementation"] = (
                    row["implementation"].strip()
                )

                row["candidate_count"] = int(
                    row["candidate_count"]
                )

                row["candidate_length"] = int(
                    row["candidate_length"]
                )

                # KDF fields are optional for older SHA-256 CSVs.
                row["kdf_N"] = int(row.get("kdf_N") or 0)

                row["kdf_r"] = int(row.get("kdf_r") or 0)

                row["kdf_p"] = int(row.get("kdf_p") or 0)

                row["kdf_max_memory_bytes"] = int(
                    row.get("kdf_max_memory_bytes") or 0
                )

                row["cpu_threads"] = int(
                    row["cpu_threads"]
                )

                row["cuda_block_size"] = int(
                    row["cuda_block_size"]
                )

                row["repetition"] = int(
                    row["repetition"]
                )

                row["runtime_ms"] = float(
                    row["runtime_ms"]
                )

                row["kernel_ms"] = float(
                    row["kernel_ms"] or 0
                )

                correct_value = (
                    row["correct"].strip().lower()
                )

                if correct_value not in ("true", "false"):
                    raise ValueError(
                        "Correctness must be true or false."
                    )

                row["correct"] = (
                    correct_value == "true"
                )

                if row["candidate_count"] <= 0:
                    raise ValueError(
                        "Candidate count must be positive."
                    )

                if row["runtime_ms"] <= 0:
                    raise ValueError(
                        "Runtime must be positive."
                    )

                if row["repetition"] <= 0:
                    raise ValueError(
                        "Repetition number must be positive."
                    )

                if not row["algorithm"] or not row["implementation"]:
                    raise ValueError(
                        "Algorithm and implementation cannot be empty."
                    )

                rows.append(row)

            except (ValueError, TypeError) as error:

                raise ValueError(
                    f"Invalid CSV data on line {line_number}: {error}"
                ) from error

    if not rows:
        raise ValueError(
            "CSV contains no benchmark measurements."
        )

    return rows


# ============================================================
# Group measurements by configuration
# ============================================================

def summarize_results(rows):

    groups = defaultdict(list)

    for row in rows:

        key = (
            row["algorithm"],
            row["implementation"],
            row["candidate_count"],
            row["candidate_length"],
            row["kdf_N"],
            row["kdf_r"],
            row["kdf_p"],
            row["kdf_max_memory_bytes"],
            row["cpu_threads"],
            row["cuda_block_size"]
        )

        groups[key].append(row)

    summaries = {}

    for key, samples in groups.items():

        runtimes = [
            sample["runtime_ms"]
            for sample in samples
        ]

        kernel_times = [
            sample["kernel_ms"]
            for sample in samples
        ]

        correct = all(
            sample["correct"]
            for sample in samples
        )

        candidate_count = key[2]

        median_runtime = statistics.median(runtimes)

        median_kernel = statistics.median(kernel_times)

        throughput = (
            candidate_count * 1000.0 /
            median_runtime
        )

        summaries[key] = {
            "repetitions": len(samples),

            "median_runtime": median_runtime,

            "minimum_runtime": min(runtimes),

            "maximum_runtime": max(runtimes),

            "median_kernel": median_kernel,

            "throughput": throughput,

            "correct": correct
        }

    return summaries


# ============================================================
# Calculate speedup and parallel efficiency
# ============================================================

def calculate_metrics(summaries):

    for key, result in summaries.items():

        algorithm = key[0]
        implementation = key[1]

        candidate_count = key[2]
        candidate_length = key[3]

        # CPU thread count is at index 8.
        threads = key[8]

        # Baseline must use identical problem and KDF parameters.
        baseline_key = (
            algorithm,
            "Sequential",
            candidate_count,
            candidate_length,
            key[4],
            key[5],
            key[6],
            key[7],
            1,
            0
        )

        if baseline_key not in summaries:

            raise ValueError(
                f"Sequential baseline missing for "
                f"{algorithm}, {candidate_count} candidates, "
                f"KDF N={key[4]}."
            )

        baseline_time = summaries[
            baseline_key
        ]["median_runtime"]

        result["speedup"] = (
            baseline_time / result["median_runtime"]
        )

        # Parallel efficiency only applies to OpenMP
        # configurations with more than one thread.
        if implementation == "OpenMP" and threads > 1:

            result["efficiency"] = (
                result["speedup"] / threads
            )

        else:

            result["efficiency"] = None


# ============================================================
# Export aggregated summary CSV
# ============================================================

def export_summary(summaries):

    output_path = OUTPUT_DIR / "FP_Summary.csv"

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    columns = [
        "algorithm",
        "implementation",
        "candidate_count",
        "candidate_length",
        "kdf_N",
        "kdf_r",
        "kdf_p",
        "kdf_max_memory_bytes",
        "cpu_threads",
        "cuda_block_size",
        "repetitions",
        "median_runtime_ms",
        "minimum_runtime_ms",
        "maximum_runtime_ms",
        "median_kernel_ms",
        "throughput_candidates_per_second",
        "speedup",
        "efficiency",
        "correct"
    ]

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()

        for key, result in sorted(summaries.items()):

            (
                algorithm,
                implementation,
                count,
                length,
                kdf_n,
                kdf_r,
                kdf_p,
                max_memory,
                threads,
                block
            ) = key

            writer.writerow({

                "algorithm": algorithm,

                "implementation": implementation,

                "candidate_count": count,

                "candidate_length": length,

                "kdf_N": kdf_n,

                "kdf_r": kdf_r,

                "kdf_p": kdf_p,

                "kdf_max_memory_bytes": max_memory,

                "cpu_threads": threads,

                "cuda_block_size": block,

                "repetitions": result["repetitions"],

                "median_runtime_ms": result["median_runtime"],

                "minimum_runtime_ms": result["minimum_runtime"],

                "maximum_runtime_ms": result["maximum_runtime"],

                "median_kernel_ms": result["median_kernel"],

                "throughput_candidates_per_second": (
                    result["throughput"]
                ),

                "speedup": result["speedup"],

                "efficiency": (
                    result["efficiency"]
                    if result["efficiency"] is not None
                    else ""
                ),

                "correct": result["correct"]
            })

    print(f"Generated summary: {output_path}")


# ============================================================
# Result lookup helpers
# ============================================================

def get_result(
    summaries,
    algorithm,
    implementation,
    candidate_count,
    threads=1,
    block_size=0,
    kdf_n=0,
    kdf_r=0,
    kdf_p=0,
    max_memory_bytes=0,
    candidate_length=16
):

    key = (
        algorithm,
        implementation,
        candidate_count,
        candidate_length,
        kdf_n,
        kdf_r,
        kdf_p,
        max_memory_bytes,
        threads,
        block_size
    )

    return summaries.get(key)


def get_scrypt_configs(summaries):

    configurations = set()

    for key in summaries:

        if key[0] == "scrypt":

            configurations.add((
                key[4],
                key[5],
                key[6],
                key[7]
            ))

    return sorted(configurations)


def get_kdf_label(config):

    n, r, p, memory = config

    memory_mb = memory / (1024 * 1024)

    return (
        f"N={n}, r={r}, p={p}, "
        f"memory={memory_mb:g} MiB"
    )


# ============================================================
# Validate experimental completeness
# ============================================================

def require_correctness(summaries):

    failures = [
        key
        for key, result in summaries.items()
        if not result["correct"]
    ]

    if failures:

        print("\nWARNING: Incorrect configurations detected:")

        for key in failures:
            print(key)

    else:

        print("\nAll recorded configurations passed correctness.")

    incomplete = [
        key
        for key, result in summaries.items()
        if result["repetitions"] != EXPECTED_REPETITIONS
    ]

    if incomplete:

        print(
            "\nWARNING: Some configurations do not contain "
            f"{EXPECTED_REPETITIONS} repetitions."
        )

        for key in incomplete:
            print(key)


# ============================================================
# Graph utilities
# ============================================================

def save_graph(fig, filename):

    output_path = OUTPUT_DIR / filename

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Generated graph: {output_path.name}")


# ============================================================
# SHA-256 CPU runtime graphs
# ============================================================

def plot_sha256_cpu_runtime(summaries, candidate_counts):

    thread_counts = [1, 2, 4, 8, 16]

    for count in candidate_counts:

        sequential = get_result(
            summaries,
            "SHA-256",
            "Sequential",
            count
        )

        if sequential is None:
            continue

        labels = ["Sequential"]

        values = [
            sequential["median_runtime"]
        ]

        for threads in thread_counts:

            result = get_result(
                summaries,
                "SHA-256",
                "OpenMP",
                count,
                threads
            )

            if result:

                labels.append(f"OMP {threads}")

                values.append(
                    result["median_runtime"]
                )

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        ax.bar(labels, values)

        ax.set_title(
            f"SHA-256 CPU Runtime - {count:,} Candidates"
        )

        ax.set_xlabel("Implementation")

        ax.set_ylabel("Median Runtime (ms)")

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.4
        )

        save_graph(
            fig,
            f"FP_SHA256_CPU_Runtime_{count}.png"
        )


# ============================================================
# SHA-256 OpenMP speedup
# ============================================================

def plot_sha256_openmp_speedup(summaries, candidate_counts):

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    threads = [1, 2, 4, 8, 16]

    for count in candidate_counts:

        values = []

        for thread_count in threads:

            result = get_result(
                summaries,
                "SHA-256",
                "OpenMP",
                count,
                thread_count
            )

            values.append(
                result["speedup"] if result else None
            )

        valid = [
            (t, v)
            for t, v in zip(threads, values)
            if v is not None
        ]

        if valid:

            ax.plot(
                [x[0] for x in valid],
                [x[1] for x in valid],
                marker="o",
                label=f"{count:,} candidates"
            )

    ax.axhline(
        1.0,
        linestyle="--",
        label="Sequential baseline"
    )

    ax.set_title("SHA-256 OpenMP Speedup")

    ax.set_xlabel("Number of CPU Threads")

    ax.set_ylabel("Speedup (x)")

    ax.set_xticks(threads)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.4
    )

    ax.legend()

    save_graph(
        fig,
        "FP_SHA256_OpenMP_Speedup.png"
    )


# ============================================================
# CUDA performance graphs
# ============================================================

def plot_cuda_metrics(summaries, candidate_counts):

    block_sizes = [128, 256, 512]

    metrics = [

        (
            "median_runtime",
            "Total Runtime (ms)",
            "FP_CUDA_TotalRuntime.png"
        ),

        (
            "median_kernel",
            "Kernel Runtime (ms)",
            "FP_CUDA_KernelRuntime.png"
        ),

        (
            "speedup",
            "End-to-End Speedup (x)",
            "FP_CUDA_Speedup.png"
        ),

        (
            "throughput",
            "Throughput (candidates/second)",
            "FP_CUDA_Throughput.png"
        )
    ]

    for metric, ylabel, filename in metrics:

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        for count in candidate_counts:

            values = []

            for block in block_sizes:

                result = get_result(
                    summaries,
                    "SHA-256",
                    "CUDA",
                    count,
                    1,
                    block
                )

                values.append(
                    result[metric] if result else None
                )

            valid = [
                (b, v)
                for b, v in zip(block_sizes, values)
                if v is not None
            ]

            if valid:

                ax.plot(
                    [x[0] for x in valid],
                    [x[1] for x in valid],
                    marker="o",
                    label=f"{count:,} candidates"
                )

        ax.set_title(
            f"CUDA SHA-256: {ylabel}"
        )

        ax.set_xlabel("Threads per CUDA Block")

        ax.set_ylabel(ylabel)

        ax.set_xticks(block_sizes)

        ax.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

        ax.legend()

        save_graph(fig, filename)


# ============================================================
# Scrypt runtime graphs
# Supports multiple N, r, p, and memory configurations.
# ============================================================

def plot_scrypt_runtime(summaries, candidate_counts):

    thread_counts = [1, 2, 4, 8]

    configurations = get_scrypt_configs(summaries)

    for count in candidate_counts:

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        plotted = False

        for config in configurations:

            n, r, p, memory = config

            label = get_kdf_label(config)

            # Sequential reference.
            sequential = get_result(
                summaries,
                "scrypt",
                "Sequential",
                count,
                kdf_n=n,
                kdf_r=r,
                kdf_p=p,
                max_memory_bytes=memory
            )

            if sequential is None:
                continue

            ax.axhline(
                sequential["median_runtime"],
                linestyle="--",
                label=f"{label} Sequential"
            )

            # OpenMP measurements.
            values = []

            for threads in thread_counts:

                result = get_result(
                    summaries,
                    "scrypt",
                    "OpenMP",
                    count,
                    threads,
                    kdf_n=n,
                    kdf_r=r,
                    kdf_p=p,
                    max_memory_bytes=memory
                )

                values.append(
                    result["median_runtime"]
                    if result else None
                )

            valid = [
                (t, v)
                for t, v in zip(thread_counts, values)
                if v is not None
            ]

            if valid:

                ax.plot(
                    [x[0] for x in valid],
                    [x[1] for x in valid],
                    marker="o",
                    label=f"{label} OpenMP"
                )

                plotted = True

        if not plotted:
            plt.close(fig)
            continue

        ax.set_title(
            f"scrypt Runtime - {count} Candidates"
        )

        ax.set_xlabel("Number of CPU Threads")

        ax.set_ylabel("Median Runtime (ms)")

        ax.set_xticks(thread_counts)

        ax.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

        ax.legend(fontsize=8)

        save_graph(
            fig,
            f"FP_Scrypt_Runtime_{count}.png"
        )


# ============================================================
# Scrypt speedup, efficiency, and throughput graphs
# ============================================================

def plot_scrypt_metrics(summaries, candidate_counts):

    thread_counts = [1, 2, 4, 8]

    configurations = get_scrypt_configs(summaries)

    metrics = [

        (
            "speedup",
            "Speedup (x)",
            "FP_Scrypt_Speedup.png"
        ),

        (
            "efficiency",
            "Parallel Efficiency (%)",
            "FP_Scrypt_Efficiency.png"
        ),

        (
            "throughput",
            "Throughput (candidates/second)",
            "FP_Scrypt_Throughput.png"
        )
    ]

    for metric, ylabel, filename in metrics:

        for count in candidate_counts:

            fig, ax = plt.subplots(
                figsize=(10, 6)
            )

            plotted = False

            for config in configurations:

                n, r, p, memory = config

                label = get_kdf_label(config)

                values = []

                for threads in thread_counts:

                    result = get_result(
                        summaries,
                        "scrypt",
                        "OpenMP",
                        count,
                        threads,
                        kdf_n=n,
                        kdf_r=r,
                        kdf_p=p,
                        max_memory_bytes=memory
                    )

                    value = (
                        result[metric]
                        if result else None
                    )

                    # Convert efficiency to percentage.
                    if (
                        metric == "efficiency"
                        and value is not None
                    ):
                        value *= 100.0

                    values.append(value)

                valid = [
                    (t, v)
                    for t, v in zip(thread_counts, values)
                    if v is not None
                    and (metric != "efficiency" or t > 1)
                ]

                if valid:

                    ax.plot(
                        [x[0] for x in valid],
                        [x[1] for x in valid],
                        marker="o",
                        label=label
                    )

                    plotted = True

            if not plotted:

                plt.close(fig)
                continue

            if metric == "speedup":

                ax.axhline(
                    1.0,
                    linestyle="--",
                    label="Sequential baseline"
                )

            ax.set_title(
                f"scrypt {ylabel} - {count} Candidates"
            )

            ax.set_xlabel("Number of CPU Threads")

            ax.set_ylabel(ylabel)

            if metric == "efficiency":
                ax.set_xticks([2, 4, 8])
            else:
                ax.set_xticks(thread_counts)

            ax.grid(
                True,
                linestyle="--",
                alpha=0.4
            )

            ax.legend(fontsize=8)

            candidate_filename = (
                filename.replace(".png", f"_{count}.png")
            )

            save_graph(
                fig,
                candidate_filename
            )


# ============================================================
# Main
# ============================================================

def main():

    print("========================================")
    print(" FP Password Hash Benchmark")
    print(" Result Analysis and Graph Generation")
    print("========================================\n")

    print(f"Input CSV: {CSV_PATH}")

    # Load original measurements.
    rows = load_results(CSV_PATH)

    print(
        f"Loaded measurements: {len(rows)}"
    )

    # Group and aggregate measurements.
    summaries = summarize_results(rows)

    # Calculate speedup and efficiency.
    calculate_metrics(summaries)

    # Prepare graph output directory.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Check experimental correctness.
    require_correctness(summaries)

    # Export aggregated CSV.
    export_summary(summaries)

    # Determine available workload sizes.
    sha_counts = sorted({
        key[2]
        for key in summaries
        if key[0] == "SHA-256"
    })

    scrypt_counts = sorted({
        key[2]
        for key in summaries
        if key[0] == "scrypt"
    })

    print("\nGenerating SHA-256 graphs...")

    plot_sha256_cpu_runtime(
        summaries,
        sha_counts
    )

    plot_sha256_openmp_speedup(
        summaries,
        sha_counts
    )

    plot_cuda_metrics(
        summaries,
        sha_counts
    )

    print("\nGenerating scrypt graphs...")

    plot_scrypt_runtime(
        summaries,
        scrypt_counts
    )

    plot_scrypt_metrics(
        summaries,
        scrypt_counts
    )

    print("\n========================================")
    print(" GRAPH GENERATION COMPLETED")
    print("========================================")

    print(f"Output directory: {OUTPUT_DIR}")

    print("\nGenerated files:")

    for path in sorted(OUTPUT_DIR.glob("FP_*")):

        print(f"  {path.name}")

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print(f"\nERROR: {error}")

        sys.exit(1)
