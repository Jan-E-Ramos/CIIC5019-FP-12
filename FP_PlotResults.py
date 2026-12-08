import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent
CSV_PATH = PROJECT_DIR / "results" / "FP_results.csv"
OUTPUT_DIR = PROJECT_DIR / "results" / "graphs"
EXPECTED_REPETITIONS = 7


def load_results(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f"Benchmark CSV not found: {file_path}")
    required = {
        "algorithm", "implementation", "candidate_count", "candidate_length",
        "cpu_threads", "cuda_block_size", "repetition", "runtime_ms",
        "kernel_ms", "correct"
    }
    rows = []
    with file_path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError("CSV has no header.")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")
        for line_number, row in enumerate(reader, start=2):
            try:
                for field in ("algorithm", "implementation"):
                    row[field] = row[field].strip()
                for field in ("candidate_count", "candidate_length", "cpu_threads",
                              "cuda_block_size", "repetition"):
                    row[field] = int(row[field])
                for field in ("kdf_N", "kdf_r", "kdf_p", "kdf_max_memory_bytes"):
                    row[field] = int(row.get(field) or 0)
                row["runtime_ms"] = float(row["runtime_ms"])
                row["kernel_ms"] = float(row.get("kernel_ms") or 0)
                correct = row["correct"].strip().lower()
                if correct not in ("true", "false"):
                    raise ValueError("Correctness must be true or false.")
                row["correct"] = correct == "true"
                if row["candidate_count"] <= 0 or row["runtime_ms"] <= 0 or row["repetition"] <= 0:
                    raise ValueError("Candidate count, runtime, and repetition must be positive.")
                if not row["algorithm"] or not row["implementation"]:
                    raise ValueError("Algorithm and implementation cannot be empty.")
                rows.append(row)
            except (ValueError, TypeError) as error:
                raise ValueError(f"Invalid CSV data on line {line_number}: {error}") from error
    if not rows:
        raise ValueError("CSV contains no benchmark measurements.")
    return rows


def summarize_results(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (
            row["algorithm"], row["implementation"], row["candidate_count"],
            row["candidate_length"], row["kdf_N"], row["kdf_r"], row["kdf_p"],
            row["kdf_max_memory_bytes"], row["cpu_threads"], row["cuda_block_size"]
        )
        groups[key].append(row)
    summaries = {}
    for key, samples in groups.items():
        runtimes = [sample["runtime_ms"] for sample in samples]
        kernels = [sample["kernel_ms"] for sample in samples]
        count = key[2]
        median_runtime = statistics.median(runtimes)
        summaries[key] = {
            "repetitions": len(samples),
            "median_runtime": median_runtime,
            "minimum_runtime": min(runtimes),
            "maximum_runtime": max(runtimes),
            "median_kernel": statistics.median(kernels),
            "throughput": count * 1000.0 / median_runtime,
            "correct": all(sample["correct"] for sample in samples),
        }
    return summaries


def calculate_metrics(summaries):
    for key, result in summaries.items():
        baseline_key = (
            key[0], "Sequential", key[2], key[3], key[4], key[5], key[6], key[7], 1, 0
        )
        if baseline_key not in summaries:
            raise ValueError(
                f"Sequential baseline missing for {key[0]}, {key[2]} candidates, KDF N={key[4]}."
            )
        result["speedup"] = summaries[baseline_key]["median_runtime"] / result["median_runtime"]
        threads = key[8]
        result["efficiency"] = (
            result["speedup"] / threads
            if key[1] == "OpenMP" and threads > 1 else None
        )


def export_summary(summaries):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "FP_Summary.csv"
    columns = [
        "algorithm", "implementation", "candidate_count", "candidate_length",
        "kdf_N", "kdf_r", "kdf_p", "kdf_max_memory_bytes", "cpu_threads",
        "cuda_block_size", "repetitions", "median_runtime_ms", "minimum_runtime_ms",
        "maximum_runtime_ms", "median_kernel_ms", "throughput_candidates_per_second",
        "speedup", "efficiency", "correct"
    ]
    with output_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        for key, result in sorted(summaries.items()):
            (algorithm, implementation, count, length, n, r, p, memory, threads, block) = key
            writer.writerow({
                "algorithm": algorithm, "implementation": implementation,
                "candidate_count": count, "candidate_length": length,
                "kdf_N": n, "kdf_r": r, "kdf_p": p,
                "kdf_max_memory_bytes": memory, "cpu_threads": threads,
                "cuda_block_size": block, "repetitions": result["repetitions"],
                "median_runtime_ms": result["median_runtime"],
                "minimum_runtime_ms": result["minimum_runtime"],
                "maximum_runtime_ms": result["maximum_runtime"],
                "median_kernel_ms": result["median_kernel"],
                "throughput_candidates_per_second": result["throughput"],
                "speedup": result["speedup"],
                "efficiency": "" if result["efficiency"] is None else result["efficiency"],
                "correct": result["correct"],
            })
    print(f"Generated summary: {output_path}")


def get_result(summaries, algorithm, implementation, count, threads=1, block=0,
               kdf_n=0, kdf_r=0, kdf_p=0, max_memory=0, candidate_length=16):
    key = (algorithm, implementation, count, candidate_length,
           kdf_n, kdf_r, kdf_p, max_memory, threads, block)
    return summaries.get(key)


def get_scrypt_configs(summaries):
    return sorted({(key[4], key[5], key[6], key[7]) for key in summaries if key[0] == "scrypt"})


def kdf_label(config):
    n, r, p, memory = config
    return f"N={n}, r={r}, p={p}, memory={memory / (1024 * 1024):g} MiB"


def require_correctness(summaries):
    failures = [key for key, value in summaries.items() if not value["correct"]]
    if failures:
        print("\nWARNING: Incorrect configurations detected:")
        for key in failures:
            print(key)
    else:
        print("\nAll recorded configurations passed correctness.")
    incomplete = [key for key, value in summaries.items()
                  if value["repetitions"] != EXPECTED_REPETITIONS]
    if incomplete:
        print(f"\nWARNING: Some configurations do not contain {EXPECTED_REPETITIONS} repetitions.")
        for key in incomplete:
            print(key)


def save_graph(fig, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated graph: {path.name}")


def plot_sha256_cpu_runtime(summaries, counts):
    for count in counts:
        sequential = get_result(summaries, "SHA-256", "Sequential", count)
        if sequential is None:
            continue
        labels = ["Sequential"]
        values = [sequential["median_runtime"]]
        for threads in (1, 2, 4, 8, 16):
            result = get_result(summaries, "SHA-256", "OpenMP", count, threads)
            if result:
                labels.append(f"OMP {threads}")
                values.append(result["median_runtime"])
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(labels, values)
        ax.set(title=f"SHA-256 CPU Runtime - {count:,} Candidates",
               xlabel="Implementation", ylabel="Median Runtime (ms)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        save_graph(fig, f"FP_SHA256_CPU_Runtime_{count}.png")


def plot_sha256_openmp_speedup(summaries, counts):
    fig, ax = plt.subplots(figsize=(9, 5))
    threads = [1, 2, 4, 8, 16]
    for count in counts:
        values = [get_result(summaries, "SHA-256", "OpenMP", count, t) for t in threads]
        valid = [(t, row["speedup"]) for t, row in zip(threads, values) if row]
        if valid:
            ax.plot([x for x, _ in valid], [y for _, y in valid], marker="o", label=f"{count:,} candidates")
    ax.axhline(1.0, linestyle="--", label="Sequential baseline")
    ax.set(title="SHA-256 OpenMP Speedup", xlabel="Number of CPU Threads", ylabel="Speedup (x)", xticks=threads)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    save_graph(fig, "FP_SHA256_OpenMP_Speedup.png")


def plot_cuda_metrics(summaries, counts):
    blocks = [128, 256, 512]
    implementations = ["CUDA", "CUDA-Optimized"]
    metrics = [
        ("median_runtime", "Total Runtime (ms)", "FP_CUDA_TotalRuntime.png"),
        ("median_kernel", "Kernel Runtime (ms)", "FP_CUDA_KernelRuntime.png"),
        ("speedup", "End-to-End Speedup (x)", "FP_CUDA_Speedup.png"),
        ("throughput", "Throughput (candidates/second)", "FP_CUDA_Throughput.png"),
    ]
    for metric, ylabel, filename in metrics:
        fig, ax = plt.subplots(figsize=(11, 6))
        for count in counts:
            for implementation in implementations:
                results = [get_result(summaries, "SHA-256", implementation, count, 1, block)
                           for block in blocks]
                valid = [(b, row[metric]) for b, row in zip(blocks, results) if row]
                if valid:
                    label = f"{count:,} {('original' if implementation == 'CUDA' else 'optimized')}"
                    ax.plot([x for x, _ in valid], [y for _, y in valid], marker="o", label=label)
        ax.set(title=f"CUDA SHA-256: {ylabel}", xlabel="Threads per CUDA Block", ylabel=ylabel,
               xticks=blocks)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8, ncol=2)
        save_graph(fig, filename)


def plot_cuda_optimization_comparison(summaries, counts):
    blocks = [128, 256, 512]
    fig, ax = plt.subplots(figsize=(11, 6))
    plotted = False
    for block in blocks:
        x_values, y_values = [], []
        for count in counts:
            original = get_result(summaries, "SHA-256", "CUDA", count, 1, block)
            optimized = get_result(summaries, "SHA-256", "CUDA-Optimized", count, 1, block)
            if original and optimized:
                ratio = original["median_runtime"] / optimized["median_runtime"]
                x_values.append(count)
                y_values.append(ratio)
        if x_values:
            ax.plot(x_values, y_values, marker="o", label=f"{block} threads/block")
            plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.axhline(1.0, linestyle="--", label="Equal runtime")
    ax.set(title="Original vs Optimized CUDA SHA-256",
           xlabel="Number of Candidates", ylabel="Original / Optimized Runtime (x)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    save_graph(fig, "FP_CUDA_Optimization_Comparison.png")


def plot_scrypt_runtime(summaries, counts):
    configurations = get_scrypt_configs(summaries)
    for count in counts:
        fig, ax = plt.subplots(figsize=(11, 6))
        plotted = False
        for config in configurations:
            n, r, p, memory = config
            label = kdf_label(config)
            sequential = get_result(summaries, "scrypt", "Sequential", count,
                                   kdf_n=n, kdf_r=r, kdf_p=p, max_memory=memory)
            if not sequential:
                continue
            ax.axhline(sequential["median_runtime"], linestyle="--", label=f"{label} Sequential")
            values = [get_result(summaries, "scrypt", "OpenMP", count, t,
                                 kdf_n=n, kdf_r=r, kdf_p=p, max_memory=memory)
                      for t in (1, 2, 4, 8)]
            valid = [(t, row["median_runtime"]) for t, row in zip((1, 2, 4, 8), values) if row]
            if valid:
                ax.plot([x for x, _ in valid], [y for _, y in valid], marker="o", label=f"{label} OpenMP")
                plotted = True
        if not plotted:
            plt.close(fig)
            continue
        ax.set(title=f"scrypt Runtime - {count} Candidates", xlabel="Number of CPU Threads",
               ylabel="Median Runtime (ms)", xticks=[1, 2, 4, 8])
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
        save_graph(fig, f"FP_Scrypt_Runtime_{count}.png")


def plot_scrypt_metrics(summaries, counts):
    configurations = get_scrypt_configs(summaries)
    metrics = [
        ("speedup", "Speedup (x)", "FP_Scrypt_Speedup"),
        ("efficiency", "Parallel Efficiency (%)", "FP_Scrypt_Efficiency"),
        ("throughput", "Throughput (candidates/second)", "FP_Scrypt_Throughput"),
    ]
    for metric, ylabel, stem in metrics:
        for count in counts:
            fig, ax = plt.subplots(figsize=(11, 6))
            plotted = False
            for config in configurations:
                n, r, p, memory = config
                values = [get_result(summaries, "scrypt", "OpenMP", count, t,
                                     kdf_n=n, kdf_r=r, kdf_p=p, max_memory=memory)
                          for t in (1, 2, 4, 8)]
                valid = []
                for threads, row in zip((1, 2, 4, 8), values):
                    if row is None:
                        continue
                    if metric == "efficiency" and threads == 1:
                        continue
                    value = row[metric]
                    if metric == "efficiency" and value is not None:
                        value *= 100.0
                    valid.append((threads, value))
                if valid:
                    ax.plot([x for x, _ in valid], [y for _, y in valid], marker="o",
                            label=kdf_label(config))
                    plotted = True
            if not plotted:
                plt.close(fig)
                continue
            if metric == "speedup":
                ax.axhline(1.0, linestyle="--", label="Sequential baseline")
            ax.set(title=f"scrypt {ylabel} - {count} Candidates", xlabel="Number of CPU Threads",
                   ylabel=ylabel, xticks=([2, 4, 8] if metric == "efficiency" else [1, 2, 4, 8]))
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(fontsize=8)
            save_graph(fig, f"{stem}_{count}.png")


def main():
    print("========================================")
    print(" FP Password Hash Benchmark")
    print(" Result Analysis and Graph Generation")
    print("========================================\n")
    print(f"Input CSV: {CSV_PATH}")
    rows = load_results(CSV_PATH)
    print(f"Loaded measurements: {len(rows)}")
    summaries = summarize_results(rows)
    calculate_metrics(summaries)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    require_correctness(summaries)
    export_summary(summaries)

    sha_counts = sorted({key[2] for key in summaries if key[0] == "SHA-256"})
    scrypt_counts = sorted({key[2] for key in summaries if key[0] == "scrypt"})

    print("\nGenerating SHA-256 graphs...")
    plot_sha256_cpu_runtime(summaries, sha_counts)
    plot_sha256_openmp_speedup(summaries, sha_counts)
    plot_cuda_metrics(summaries, sha_counts)
    plot_cuda_optimization_comparison(summaries, sha_counts)

    print("\nGenerating scrypt graphs...")
    plot_scrypt_runtime(summaries, scrypt_counts)
    plot_scrypt_metrics(summaries, scrypt_counts)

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
