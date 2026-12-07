"""Figure: milliseconds per query vs HR@10 for all 5 models (fixed, v5, v6, v6-lite, ConvTraj, full scan).
   python speed_accuracy_figure.py <unpacked ALL_RESULTS folder> <output.png>"""
import sys, json, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker
base, out = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "legend.frameon": False, "savefig.dpi": 170, "savefig.bbox": "tight"})
C = pd.read_csv(f"{base}/figures/all_curves.csv"); K = 10
COL = {"fixed": "#666666", "v5 learned budget": "#f47230", "v6 learned stopping": "#257de0", "v6-lite stopping": "#6a4ce2"}
runs = ["porto_dtw_64", "porto_dtw_256", "porto_frechet_64", "geolife_dtw_64", "geolife_frechet_64"]
fig, axs = plt.subplots(1, 5, figsize=(20, 4.4), sharey=True)
for ax, run in zip(axs, runs):
    tm = json.load(open(f"{base}/results/final/{run}/timing.json")); cc = C[(C.run == run) & (C["filter"] == "brute")]
    for meth, col in COL.items():
        d = cc[cc.method == meth].sort_values("avg_checks")
        call = {"v6 learned stopping": tm["brute_v6_single_call_ms"], "v6-lite stopping": tm["brute_v6lite_single_call_ms"]}.get(meth, 0)
        rounds = (d.avg_checks - K) / 10 + 1 if meth.startswith("v6") else 0
        ax.plot(tm["brute"]["query_ms"] + d.avg_checks * tm["exact_check_us"] / 1000 + rounds * call, d["HR@10"], "o-", color=col, lw=2, ms=4, label=meth)
    b = cc[cc.method == "convtraj"].iloc[0]
    ax.scatter([tm["brute"]["query_ms"]], [b["HR@10"]], s=80, color="#ec4647", zorder=5, label="ConvTraj alone")
    ax.scatter([tm["exact_scan_ms"]], [1.0], s=120, marker="*", color="#191919", zorder=5, label="full exact scan")
    ax.set_xscale("log"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_title(run.replace("_", " "))
axs[0].set_ylabel("HR@10"); axs[0].legend(fontsize=8, loc="lower right")
fig.supxlabel("milliseconds per query (log scale, 1 CPU thread)")
fig.tight_layout(); fig.savefig(out)
