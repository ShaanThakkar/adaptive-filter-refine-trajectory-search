"""Collect every result JSON into two tables (printed + saved as CSV).
   python summarize.py
results/summary_accuracy.csv : run | method | param | avg exact checks | HR@10   (+ the baseline rows)
results/summary_timing.csv   : run | part   | build s | query ms | recall@10 | recall@50 | refine ms"""
import os, glob, json
import pandas as pd
from config import RESULTS_DIR

acc, tim = [], []
for p in sorted(glob.glob(os.path.join(RESULTS_DIR, "eval_*.json"))):
    r = json.load(open(p))
    tag = f"{r['run']} ({r['emb_metric']})"
    for k, v in r["baseline"].items():
        acc.append({"run": tag, "method": "baseline", "param": k, "avg_checks": 0, "HR": v})
    for row in r["curve"]:
        acc.append({"run": tag, "method": row["method"], "param": row["param"],
                    "avg_checks": round(row["avg_checks"], 1), "HR": row[f"HR@{r['k']}"]})
for p in sorted(glob.glob(os.path.join(RESULTS_DIR, "bench_*_*.json"))):
    r = json.load(open(p)); res = r["result"]
    if r["part"] == "refine":
        for name, v in res.items():
            tim.append({"run": r["run"], "part": f"refine {name}", "avg_checks": v["avg_checks"], "query_ms": v["ms_per_query"]})
    else:
        tim.append({"run": r["run"], "part": r["part"], "build_s": res.get("build_s"), "query_ms": res.get("query_ms", res.get("ms_per_query")),
                    "recall@10": res.get("recall@10"), "recall@50": res.get("recall@50"), "host": r.get("host")})

pd.set_option("display.width", 200, "display.max_rows", 500)
if acc:
    A = pd.DataFrame(acc); A.to_csv(os.path.join(RESULTS_DIR, "summary_accuracy.csv"), index=False)
    print("\n=== ACCURACY vs EXACT CHECKS (HR@10 unless the baseline row says otherwise) ===")
    print(A.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
if tim:
    T = pd.DataFrame(tim); T.to_csv(os.path.join(RESULTS_DIR, "summary_timing.csv"), index=False)
    print("\n=== TIMING (single thread, ms per query) ===")
    print(T.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\nSaved summary_accuracy.csv and summary_timing.csv in", RESULTS_DIR)
