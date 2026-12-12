"""Time fixed inference workloads and record comparable runs."""

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter_ns


ROOT = Path(__file__).resolve().parent
HISTORY_PATH = ROOT / "benchmark_results.jsonl"
WORKLOAD_VERSION = 1
WARMUPS = 2
REPEATS = 5
FORWARD_LENGTHS = (32, 256)
GENERATION_PROMPT = (
    "Explain how a transformer pays attention to earlier tokens. "
    "Include a worked example."
)
MAX_NEW_TOKENS = 16


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def measure(call, synchronize):
    for _ in range(WARMUPS):
        call()
    synchronize()

    samples_ms = []
    for _ in range(REPEATS):
        start = perf_counter_ns()
        output = call()
        synchronize()
        samples_ms.append((perf_counter_ns() - start) / 1_000_000)
    return {"median_ms": median(samples_ms), "samples_ms": samples_ms}, output


def run_benchmark() -> dict:
    import torch
    import transformers

    import engine

    device = engine.MODEL.device

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    record = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "settings": {
            "workload_version": WORKLOAD_VERSION,
            "machine": platform.node(),
            "platform": platform.platform(),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "cpu_threads": torch.get_num_threads(),
            "model": engine.MODEL_NAME,
            "model_revision": getattr(engine.MODEL.config, "_commit_hash", None),
            "dtype": str(next(engine.MODEL.parameters()).dtype),
            "warmups": WARMUPS,
            "repeats": REPEATS,
        },
        "workloads": {},
    }

    for tokens in FORWARD_LENGTHS:
        ids = torch.arange(1_000, 1_000 + tokens, device=device).unsqueeze(0)
        timings, _ = measure(lambda: engine.forward(ids), synchronize)
        record["workloads"][f"forward_{tokens}"] = timings

    timings, continuation = measure(
        lambda: engine.generate(GENERATION_PROMPT, max_new_tokens=MAX_NEW_TOKENS),
        synchronize,
    )
    timings["output_sha256"] = hashlib.sha256(continuation.encode()).hexdigest()
    record["workloads"][f"generate_up_to_{MAX_NEW_TOKENS}"] = timings
    return record


def read_history() -> list[dict]:
    if HISTORY_PATH.exists():
        with HISTORY_PATH.open(encoding="utf-8") as history:
            return [json.loads(line) for line in history if line.strip()]
    return []


def print_run(run: dict, previous: dict | None = None) -> None:
    settings = run["settings"]
    revision = run["commit"][:8] + (" (dirty)" if run["dirty"] else "")
    print(f"{run['time']}  {revision}  {settings['machine']} / {settings['device']}")
    for name, result in run["workloads"].items():
        elapsed = result["median_ms"]
        comparison = ""
        if previous is not None:
            baseline = previous["workloads"][name]
            if result.get("output_sha256") == baseline.get("output_sha256"):
                change = (elapsed / baseline["median_ms"] - 1) * 100
                comparison = f"  ({change:+.1f}%)"
            else:
                comparison = "  (generated text changed)"
        print(f"  {name:<20} {elapsed:>9.2f} ms{comparison}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="Show recorded runs.")
    args = parser.parse_args()

    history = read_history()
    if args.history:
        for run in history:
            print_run(run)
        if not history:
            print("No benchmarks recorded yet.")
        return

    run = run_benchmark()
    previous = next(
        (entry for entry in reversed(history) if entry["settings"] == run["settings"]),
        None,
    )
    with HISTORY_PATH.open("a", encoding="utf-8") as history_file:
        history_file.write(json.dumps(run) + "\n")

    if previous is not None:
        print(f"Compared with {previous['commit'][:8]} at {previous['time']}.")
    else:
        print("First run with these settings.")
    print_run(run, previous)


if __name__ == "__main__":
    main()
