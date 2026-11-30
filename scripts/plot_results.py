"""Plot the recorded native dev summaries; no metrics are recomputed."""
import json
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT.parent / "mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15,
                     "axes.linewidth": 2, "lines.linewidth": 2,
                     "svg.fonttype": "none", "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.facecolor": "white"})


def read(name):
    return [json.loads(line) for line in (ROOT / "results" / name).read_text().splitlines()]


def main(prefix="native-"):
    fig, ax = plt.subplots(figsize=(11, 7.4))
    max_latency = 0.0
    specs = [("graph", "M", 8, "efSearch", "#0F4D92", "o"),
             ("graph", "M", 16, "efSearch", "#3775BA", "s"),
             ("cluster", "nlist", 32, "nprobe", "#B64342", "^"),
             ("cluster", "nlist", 64, "nprobe", "#42949E", "D")]
    for name, build_key, build_value, query_key, color, marker in specs:
        rows = sorted([r for r in read(prefix + name + "-dev.jsonl") if r["build"][build_key] == build_value],
                      key=lambda r: r["search"][query_key])
        max_latency = max(max_latency, max(r["search_p50_ms"] for r in rows))
        ax.plot([r["search_p50_ms"] for r in rows], [r["ann_recall10"] for r in rows],
                color=color, marker=marker, markersize=8,
                label=("NSW " if name == "graph" else "IVF-Flat ") + f"{build_key}={build_value}")
        for i, row in enumerate(rows):
            offset = (0, -23) if name == "graph" and build_value == 8 else (0, 13)
            if name == "cluster" and build_value == 32:
                offset = (12, -22) if i == 2 else (7, 12)
            if name == "cluster" and build_value == 64:
                offset = (5, -23)
            ax.annotate(str(row["search"][query_key]), (row["search_p50_ms"], row["ann_recall10"]),
                        xytext=offset, textcoords="offset points", ha="center", color=color, fontsize=13)
    exact = read(prefix + "exact-dev.jsonl")[0]
    max_latency = max(max_latency, exact["search_p50_ms"])
    ax.scatter(exact["search_p50_ms"], exact["ann_recall10"], marker="*", s=180,
               color="#333333", label="Exact", zorder=5)
    ax.annotate("Exact", (exact["search_p50_ms"], exact["ann_recall10"]),
                xytext=(-28, 14), textcoords="offset points", fontsize=13, color="#333333")
    ax.set(xlabel="Search latency P50 (ms)", ylabel="ANN Recall@10",
           title=("Native" if prefix == "native-" else "Course") + " dev set: latency vs recall",
           xlim=(-0.02 * max_latency, 1.11 * max_latency), ylim=(0.43, 1.075))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(width=2)
    ax.grid(axis="y", color="#e5e9ed", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=13)
    context = "macOS native, not Docker" if prefix == "native-" else "course Docker container"
    fig.text(0.5, 0.015, "Labels: efSearch (NSW), nprobe (IVF-Flat). 10 queries, 3 repetitions; " + context + ".",
             ha="center", fontsize=11, color="#526578")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    target = ROOT / "figures"
    target.mkdir(exist_ok=True)
    fig.savefig(target / "recall-latency.svg", bbox_inches="tight")
    fig.savefig(target / "recall-latency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="native-", help="raw result filename prefix; use --prefix '' for course files")
    main(parser.parse_args().prefix)
