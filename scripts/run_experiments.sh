#!/usr/bin/env bash
# Run on the host, from the repository. Requires the course Docker image/models.
# Usage: bash scripts/run_experiments.sh [all|search|embed|online|memory]
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-all}
case "$mode" in all|search|embed|online|memory) ;; *) echo "Unknown stage: $mode" >&2; exit 2 ;; esac
mkdir -p results
export LAB_BLAS_THREADS=${LAB_BLAS_THREADS:-1}
bench() { docker compose exec -T -e "LAB_BLAS_THREADS=$LAB_BLAS_THREADS" lab bench "$@"; }
container_tools() { docker compose exec -T -e "LAB_BLAS_THREADS=$LAB_BLAS_THREADS" lab python - "$@" < scripts/experiment_tools.py; }
git rev-parse HEAD > results/code_commit.txt
git status --porcelain -- indexes scripts tests benchmark Dockerfile compose.yaml > results/code_status.txt
git diff --binary -- indexes scripts tests benchmark Dockerfile compose.yaml > results/uncommitted.patch
docker compose config > results/compose-effective.yaml
container_tools environment > results/environment.json

if [[ "$mode" == all || "$mode" == embed ]]; then
    bench embed > results/embed.jsonl
fi
if [[ "$mode" == all || "$mode" == search ]]; then
    bench search exact > results/exact-dev.jsonl
    bench search graph \
      --build M=8,efConstruction=100 --build M=16,efConstruction=100 \
      --search efSearch=64 --search efSearch=128 --search efSearch=256 > results/graph-dev.jsonl
    bench search cluster \
      --build nlist=32,niter=20,seed=42 --build nlist=64,niter=20,seed=42 \
      --search nprobe=1 --search nprobe=4 --search nprobe=8 > results/cluster-dev.jsonl
    python3 scripts/experiment_tools.py select
    bench search exact --split test > results/exact-test.jsonl
    for name in graph cluster; do
        build=$(python3 -c 'import json,sys; print(json.dumps(json.load(open("results/selected.json"))[sys.argv[1]]["build"]))' "$name")
        search=$(python3 -c 'import json,sys; print(json.dumps(json.load(open("results/selected.json"))[sys.argv[1]]["search"]))' "$name")
        bench search "$name" --split test --build "$build" --search "$search" > "results/$name-test.jsonl"
    done
fi
if [[ "$mode" == all || "$mode" == memory ]]; then
    container_tools memory > results/index-memory.jsonl
fi
if [[ "$mode" == all || "$mode" == online ]]; then
    test -s results/selected.json
    bench online exact --split test > results/online-exact.jsonl
    for name in graph cluster; do
        build=$(python3 -c 'import json,sys; print(json.dumps(json.load(open("results/selected.json"))[sys.argv[1]]["build"]))' "$name")
        if [[ "$name" == graph ]]; then
            bench online graph --split test --build "$build" \
              --search efSearch=64 --search efSearch=256 > results/online-graph.jsonl
        else
            bench online cluster --split test --build "$build" \
              --search nprobe=1 --search nprobe=8 > results/online-cluster.jsonl
        fi
    done
fi
