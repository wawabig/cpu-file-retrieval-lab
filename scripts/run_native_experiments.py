"""Native fallback using UNMODIFIED official runner; no encoder/LLM timings.

Run from repository: /path/to/venv/bin/python scripts/run_native_experiments.py
Stages are sequential to prevent benchmarks competing for CPU. Native numbers
are not course Docker CPU-4-vCPU measurements. Requires NumPy and LangGraph.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
os.environ["LAB_EXECUTION_CONTEXT"] = "native macOS fallback; NOT course Docker / 4-vCPU environment"
os.environ.setdefault("LAB_BLAS_THREADS", "1")
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = os.environ["LAB_BLAS_THREADS"]


def run(output, arguments):
    with (RESULTS / output).open("w") as stream:
        subprocess.run(arguments, stdout=stream, check=True)


def bench(output, *arguments):
    run("native-" + output + ".jsonl", [sys.executable, "-m", "benchmark.runner", *arguments])


def metadata():
    run("native-environment.json", [sys.executable, "scripts/experiment_tools.py", "environment"])
    run("native-pip-freeze.txt", [sys.executable, "-m", "pip", "freeze"])
    run("native-code-commit.txt", ["git", "rev-parse", "HEAD"])
    source_paths = ["indexes", "scripts", "tests", "benchmark", "Dockerfile", "compose.yaml"]
    run("native-code-status.txt", ["git", "status", "--porcelain", "--", *source_paths])
    run("native-uncommitted.patch", ["git", "diff", "--binary", "--", *source_paths])
    paths = ["indexes/graph.py", "indexes/cluster.py", "benchmark/runner.py", "data/documents.npy", "data/questions.npy", "data/exact_top50.npy"]
    paths += sorted(str(p) for folder in ("scripts", "tests") for p in Path(folder).rglob("*") if p.suffix in (".py", ".sh"))
    (RESULTS / "native-file-sha256.json").write_text(json.dumps({p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}, indent=2) + "\n")
    if sys.platform == "darwin":
        hardware = subprocess.run(["/usr/sbin/sysctl", "machdep.cpu.brand_string", "hw.memsize", "hw.ncpu"],
                                  capture_output=True, text=True)
        (RESULTS / "native-hardware.txt").write_text(hardware.stdout + hardware.stderr)


def dev():
    bench("exact-dev", "search", "exact")
    bench("graph-dev", "search", "graph", "--build", "M=8,efConstruction=100", "--build", "M=16,efConstruction=100",
          "--search", "efSearch=64", "--search", "efSearch=128", "--search", "efSearch=256")
    bench("cluster-dev", "search", "cluster", "--build", "nlist=32,niter=20,seed=42", "--build", "nlist=64,niter=20,seed=42",
          "--search", "nprobe=1", "--search", "nprobe=4", "--search", "nprobe=8")
    subprocess.run([sys.executable, "scripts/experiment_tools.py", "select", "--prefix", "native-"], check=True)


def test():
    chosen = json.loads((RESULTS / "native-selected.json").read_text())
    bench("exact-test", "search", "exact", "--split", "test")
    for name in ("graph", "cluster"):
        bench(name + "-test", "search", name, "--split", "test", "--build", json.dumps(chosen[name]["build"]),
              "--search", json.dumps(chosen[name]["search"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=["all", "metadata", "dev", "test", "memory"])
    stage = parser.parse_args().stage
    if stage in ("all", "metadata"):
        metadata()
    if stage in ("all", "dev"):
        dev()
    if stage in ("all", "test"):
        test()
    if stage in ("all", "memory"):
        run("native-index-memory.jsonl", [sys.executable, "scripts/experiment_tools.py", "memory"])
