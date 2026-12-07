"""Figure: where each rule stops on one easy and one hard real query (porto dtw 64, rules tuned for HR@10 = 0.98).
   python where_rules_stop.py <unpacked ALL_RESULTS folder> <output.png>"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
base, out = sys.argv[1], sys.argv[2]
run = "porto_dtw_64"; R = f"{base}/results/final/{run}/"; K = 10; T = 0.98
Z = np.load(R + "candidates_brute.npz"); PQ = pd.read_csv(R + "per_query.csv")
idx, E, X, tk = Z["idx"], Z["dist"].astype(float), Z["exact_cand"].astype(float), Z["true_k"]
istrue = np.array([np.isin(idx[q], tk[q]) for q in range(len(idx))])
need = PQ.need_all10.values
def gap(q, t=1.1):
    r = E[q, K:50] / np.maximum(E[q, K - 1:49], 1e-12); h = np.nonzero(r > t)[0]
    return int(np.clip(K + h[0] if len(h) else 50, K + 2, 50))
m = lambda meth, q: int(PQ[f"m_{meth}@{T}"].iloc[q])
hits = lambda q, mm: int(istrue[q, :mm].sum())
easy = [q for q in range(len(idx)) if need[q] <= 15 and m("v6-lite stopping", q) <= 20 and hits(q, m("v6-lite stopping", q)) == 10 and m("v5 learned budget", q) <= 40]
hard = [q for q in range(len(idx)) if 55 <= need[q] <= 95 and hits(q, m("v6-lite stopping", q)) == 10 and hits(q, 80) < 10 and hits(q, m("v5 learned budget", q)) == 10]
qe = sorted(easy, key=lambda q: need[q])[len(easy) // 2]
qh = 89 if 89 in hard else hard[0]
def rules(q): return [("ConvTraj alone", 10, "#ec4647"), ("fixed c·k (c = 8)", 80, "#666666"), ("v1 gap rule (t = 1.1)", gap(q), "#ee7fac"),
    ("v3 calibrated radius", m("v3 radius", q), "#00b894"), ("v4 bound", m("v4 bound", q), "#f2a600"), ("v5 learned budget", m("v5 learned budget", q), "#f47230"),
    ("v6 learned stopping", m("v6 learned stopping", q), "#257de0"), ("v6-lite stopping", m("v6-lite stopping", q), "#6a4ce2"), ("oracle (needs the answer)", int(need[q]), "#191919")]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 170, "savefig.bbox": "tight"})
fig, axs = plt.subplots(2, 2, figsize=(15, 7.6), sharex="col", gridspec_kw={"height_ratios": [1, 1.35]})
for c, (q, title) in enumerate(((qe, f"EASY query #{qe}: all 10 found by check {need[qe]}"), (qh, f"HARD query #{qh}: all 10 found only by check {need[qh]}"))):
    rr = rules(q); n = max(60, min(300, max(r[1] for r in rr) + 10)); xs = np.arange(1, n + 1)
    a1, a2 = axs[0, c], axs[1, c]
    a1.scatter(xs[~istrue[q, :n]], X[q, :n][~istrue[q, :n]], s=10, color="#bbbbbb", label="other candidates")
    a1.scatter(xs[istrue[q, :n]], X[q, :n][istrue[q, :n]], s=40, color="#008a17", label="true top-10", zorder=3)
    a1.set_title(title, fontsize=11); a1.grid(color="#eeeeee")
    if c == 0: a1.set_ylabel("exact DTW distance"); a1.legend(loc="lower right", frameon=False, fontsize=9)
    for i, (name, mm, col) in enumerate(rr):
        y = len(rr) - 1 - i; mm = min(mm, n)
        a2.barh(y, mm, height=.62, color=col, alpha=.85)
        a2.text(mm + n * 0.01, y, f"{mm} · {hits(q, mm)}/10", va="center", fontsize=9)
    a2.set_yticks(range(len(rr))); a2.set_yticklabels([r[0] for r in rr][::-1] if c == 0 else [])
    a2.set_xlim(0, n * 1.18); a2.grid(axis="x", color="#eeeeee"); a2.set_xlabel("exact checks (position in the ConvTraj ranking)")
    for xv in xs[istrue[q, :n]]: a2.axvline(xv, color="#008a17", lw=.7, alpha=.35)
fig.suptitle("Where each rule stops on two real Porto DTW queries (bar = checks used · true neighbours found; rules tuned for HR@10 = 0.98)", fontsize=11)
fig.tight_layout(); fig.savefig(out)
