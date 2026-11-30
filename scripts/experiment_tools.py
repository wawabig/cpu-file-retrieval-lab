"""Bookkeeping only; all reported benchmark timings come from official bench."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def select(prefix=""):
    root = Path("results")
    chosen = {}
    for name in ("graph", "cluster"):
        rows = [json.loads(line) for line in (root / (prefix + name + "-dev.jsonl")).read_text().splitlines()]
        rows = [row for row in rows if row.get("type") == "summary"]
        eligible = [row for row in rows if row["ann_recall10"] >= 0.95]
        # Prespecified rule: fastest median at >=95% recall, then hit rate.
        # If none reaches threshold, prefer highest recall, then hit rate.
        key = ((lambda r: (r["search_p50_ms"], -r["file_hit5"], -r["ann_recall10"]))
               if eligible else (lambda r: (-r["ann_recall10"], -r["file_hit5"], r["search_p50_ms"])))
        winner = min(eligible or rows, key=key)
        chosen[name] = {"build": winner["build"], "search": winner["search"], "dev_summary": winner}
    chosen["selection_rule"] = "min P50 among dev Recall@10 >= .95; tie: max Hit@5 then recall; fallback: max recall, max Hit@5, min P50"
    (root / (prefix + "selected.json")).write_text(json.dumps(chosen, indent=2) + "\n")


def environment():
    import numpy as np
    cpu = platform.processor()
    try:
        cpu_text = Path("/proc/cpuinfo").read_text()
        cpu = next((line.split(":", 1)[1].strip() for line in cpu_text.splitlines() if line.startswith("model name")), cpu)
    except OSError:
        pass
    try:
        memory = Path("/proc/meminfo").read_text().splitlines()[0]
    except OSError:
        memory = "unavailable"
    print(json.dumps({"platform": platform.platform(), "machine": platform.machine(), "cpu": cpu,
                      "logical_cpus_visible": os.cpu_count(), "memory": memory,
                      "python": sys.version, "numpy": np.__version__,
                      "LAB_BLAS_THREADS": os.environ.get("LAB_BLAS_THREADS", "1"),
                      "execution_context": os.environ.get("LAB_EXECUTION_CONTEXT", "course Docker container"),
                      "source": "observed runtime; CPU count and memory may describe host rather than cgroup limits"}, indent=2))


def memory():
    # Set before importing NumPy, matching the fixed runner's thread policy.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = os.environ.get("LAB_BLAS_THREADS", "1")
    import importlib
    import numpy as np
    sys.path.insert(0, str(Path.cwd()))

    def retained_size(obj, seen):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        size = sys.getsizeof(obj)
        if isinstance(obj, np.ndarray):
            # getsizeof includes payload for owning arrays; traverse view base.
            return size + (retained_size(obj.base, seen) if obj.base is not None else 0)
        if isinstance(obj, dict):
            return size + sum(retained_size(k, seen) + retained_size(v, seen) for k, v in obj.items())
        if isinstance(obj, (list, tuple, set)):
            return size + sum(retained_size(item, seen) for item in obj)
        if hasattr(obj, "__dict__"):
            return size + retained_size(vars(obj), seen)
        return size

    x = np.load("data/documents.npy")
    for name, builds in (("graph", [{"M": 8, "efConstruction": 100}, {"M": 16, "efConstruction": 100}]),
                         ("cluster", [{"nlist": 32, "niter": 20, "seed": 42}, {"nlist": 64, "niter": 20, "seed": 42}])):
        for build in builds:
            index = importlib.import_module("indexes." + name).Index(x, **build)
            size = retained_size(index, {id(x)})
            print(json.dumps({"index": name, "build": build, "retained_index_bytes": size,
                              "owned_vector_bytes": index.vectors.nbytes,
                              "structure_bytes_excluding_vector_payload": size - index.vectors.nbytes,
                              "measurement": "recursive sys.getsizeof of retained index; excludes caller input, temporary build allocations, interpreter and allocator overhead"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["select", "environment", "memory"])
    parser.add_argument("--prefix", default="")
    args = parser.parse_args()
    if args.mode == "select":
        select(args.prefix)
    else:
        {"environment": environment, "memory": memory}[args.mode]()
