# plot_results.py
"""
Plotting utility for DDP benchmark CSV logs produced by train_ddp.py.

Inputs
------
One or more CSV files (e.g., results/logs/cpu_p2.csv results/logs/cpu_p4.csv).

Outputs (saved into --outdir)
-----------------------------
1) epoch_time_vs_p.png     - last epoch time vs world_size
2) throughput_vs_p.png     - last epoch throughput vs world_size
3) speedup_vs_p.png        - speedup relative to smallest P per (device, backend)
4) acc_vs_time.png         - validation accuracy vs wall time curves

Example
-------
python plot_results.py --inputs results/logs/*.csv --outdir results/plots
"""

import argparse
import os

import pandas as pd
import matplotlib.pyplot as plt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="CSV log files")
    ap.add_argument("--outdir", default="./results/plots")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load and tag each CSV so we can plot multiple runs together.
    dfs = []
    for path in args.inputs:
        df = pd.read_csv(path)
        df["source"] = os.path.basename(path).replace(".csv", "")
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)

    # Use last epoch per run (each CSV is one run).
    last = df.sort_values("epoch").groupby("source").tail(1)

    # 1) Epoch time vs world_size (P)
    plt.figure()
    plt.scatter(last["world_size"], last["epoch_time_sec"])
    for _, r in last.iterrows():
        plt.text(r["world_size"], r["epoch_time_sec"], r["source"])
    plt.xlabel("world_size (P)")
    plt.ylabel("epoch_time_sec (last epoch)")
    plt.title("Epoch time vs P (last epoch)")
    plt.savefig(f"{args.outdir}/epoch_time_vs_p.png", bbox_inches="tight")
    plt.close()

    # 2) Throughput vs world_size (P)
    plt.figure()
    plt.scatter(last["world_size"], last["throughput_img_per_sec"])
    for _, r in last.iterrows():
        plt.text(r["world_size"], r["throughput_img_per_sec"], r["source"])
    plt.xlabel("world_size (P)")
    plt.ylabel("throughput_img_per_sec (last epoch)")
    plt.title("Throughput vs P (last epoch)")
    plt.savefig(f"{args.outdir}/throughput_vs_p.png", bbox_inches="tight")
    plt.close()

    # 3) Speedup vs P, relative to smallest P per (device, backend).
    # Baseline = minimum world_size within same (device, backend) group.
    base = (
        last.sort_values(["device", "backend", "world_size"])
        .groupby(["device", "backend"])
        .head(1)
    )
    base_map = {(r["device"], r["backend"]): r["epoch_time_sec"] for _, r in base.iterrows()}

    last2 = last.copy()
    last2["speedup"] = last2.apply(
        lambda r: base_map.get((r["device"], r["backend"]), None) / r["epoch_time_sec"],
        axis=1,
    )

    plt.figure()
    plt.scatter(last2["world_size"], last2["speedup"])
    for _, r in last2.iterrows():
        plt.text(r["world_size"], r["speedup"], r["source"])
    plt.xlabel("world_size (P)")
    plt.ylabel("speedup (relative to smallest P for device/backend)")
    plt.title("Speedup vs P (last epoch)")
    plt.savefig(f"{args.outdir}/speedup_vs_p.png", bbox_inches="tight")
    plt.close()

    # 4) Accuracy vs wall time curves
    plt.figure()
    for src, g in df.groupby("source"):
        plt.plot(g["wall_time_sec"], g["val_acc"], marker="o", label=src)
    plt.xlabel("wall_time_sec")
    plt.ylabel("val_acc")
    plt.title("Accuracy vs wall time")
    plt.legend()
    plt.savefig(f"{args.outdir}/acc_vs_time.png", bbox_inches="tight")
    plt.close()

    print("Saved plots to:", args.outdir)


if __name__ == "__main__":
    main()
