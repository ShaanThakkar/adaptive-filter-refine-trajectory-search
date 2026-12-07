# Adaptive Filter-and-Refine for Fast and Accurate Trajectory Similarity Search

CSC 8713 Spatial Database Systems · Georgia State University · Fall 2026
Shaan Thakkar and Pouya Afshin

## What this project does

Given one query trip, we want the 10 most similar trips in a database, measured by an exact
distance (DTW or discrete Fréchet). Exact search is accurate but slow. Learned embeddings
(ConvTraj) are fast but miss many of the true neighbours.

The standard fix is **filter-and-refine**: find candidates with the embeddings, then re-check a
fixed number of them with the exact distance. We show that one fixed number wastes work, because
most queries need only a few checks and a few need hundreds.

**Our method, v6-lite**, re-checks candidates in rounds of 10. After each round, a small logistic
regression model reads 23 clues and estimates whether all 10 true neighbours have been found.
It stops as soon as it is confident enough.

## Main results (1,000 test queries, 5-fold cross-validation)

At the same 99% accuracy (HR@10), compared with the best fixed budget:

| Model | Fewer exact checks | Less time |
|---|---|---|
| Porto DTW 64 | 45.4% | 36.4% |
| Porto DTW 256 | 45.3% | 31.6% |
| Porto Fréchet 64 | 44.2% | 26.9% |
| GeoLife DTW 64 | 31.9% | 30.4% |
| GeoLife Fréchet 64 | 43.3% | 40.4% |

- v6-lite is 23–67× faster than checking every trip exactly.
- With approximate (ANN) filters, FAISS IVF and HNSW, v6-lite keeps its advantage: 39–51% fewer
  exact checks wherever the filter still allows 99% accuracy.
- GeoLife DTW tops out near 98.4% accuracy, because about 6% of its queries have a true neighbour
  outside the top 300 candidates.

## Methods compared

| Name | Idea |
|---|---|
| ConvTraj alone | No exact checks; trust the embedding |
| Fixed c·k | Re-check the same number of candidates for every query (baseline) |
| v1 gap | Stop at the first big jump in embedding distance |
| v2 / v3 radius | Keep candidates within (1+ε) of the 10th distance; v3 tunes ε |
| v4 bound | Stop when a learned lower bound rules out the next candidate |
| v5 learned budget | Gradient boosting predicts the number of checks once |
| v6 learned stopping | Gradient boosting decides every 10 checks |
| **v6-lite (ours)** | Same rounds as v6, with a fast logistic regression model |
| Oracle | Knows the answer; an upper bound only |

## Repository structure

| Folder | What it is | Where it runs |
|---|---|---|
| `1_server_pipeline/` | Setup, data, ConvTraj training, exact distances, all experiments, figures | A SLURM GPU cluster (we used the GSU cluster) |
| `2_extra_analysis/` | Small scripts run afterwards on the results: fair same-accuracy comparison and extra figures | Any computer with Python, numpy, pandas, matplotlib |
| `results/` | Small result tables (CSV, JSON) used in the report | – |

Main files in `1_server_pipeline/`:

| File | Purpose |
|---|---|
| `config.py` | Paths and split sizes (edit the paths for your machine) |
| `prepare_data.py` | 3,000 train / 1,000 query / 6,000 database split and distance matrices |
| `patch_convtraj.py`, `train_run.py` | Make ConvTraj read our split; train and save the trip vectors |
| `exact_dist.py`, `check_ground_truth.py` | Exact DTW / Fréchet / Hausdorff (numba) and the check against the given matrices |
| `evaluate.py`, `bench.py`, `summarize.py` | First round: baselines and simple rules v1–v4, timing |
| `analyze_data.py` | Data analysis: needed budgets, crowding, clues, first v5 test |
| `experiments.py` | **Final experiments:** 3 filters × all rules (fixed, v1–v4, v5, v6, v6-lite, oracle), 5-fold CV, same-accuracy selection, measured time |
| `hnsw_worker.py` | Runs HNSW in its own process so a crash cannot stop the rest |
| `experiments.py --ann`, `ann_worker.py`, `ann_summary.py` | ANN study: one IVF/HNSW filter per process; tables, figures, `ANN_REPORT.md` |
| `make_figures.py` | Figures and the final summary |
| `*.sbatch`, `run_all.sh`, `run_final.sh`, `run_ann.sh` | SLURM job files and launchers |

## Setup

Python 3 with:

```
pip install numpy pandas scikit-learn numba matplotlib hnswlib faiss-cpu torch
```

If hnswlib crashes with "Illegal instruction", rebuild it from source:

```
HNSWLIB_NO_NATIVE=1 pip install --no-cache-dir --force-reinstall --no-deps --no-binary hnswlib hnswlib
```

## Data and models

We do not include the data. `00_setup.sh` downloads it and clones the code we build on:

- **Data:** the 10,000-trip Porto and GeoLife sets with exact distance matrices, from the
  [SIMformer repository](https://github.com/SUSTC-ChuangYANG/SIMformer).
- **ConvTraj:** cloned from the [authors' repository](https://github.com/Proudc/ConvTraj) and
  patched by `patch_convtraj.py`. ConvTraj's code is not copied into this repository.

## How to run

On the cluster, from `1_server_pipeline/`:

1. `bash 00_setup.sh` (login node, once): conda environment `trajsim`, clones ConvTraj, downloads the SIMformer data
2. `bash run_all.sh`: prepare data → patch ConvTraj → train the 5 models (`train.sbatch`) → first evaluation (`evaluate.py`, `bench.py`) → summary
3. `sbatch analyze.sbatch`: data analysis (`analyze_data.py`)
4. `bash run_final.sh`: final experiments for all 5 models in parallel (`experiments.py`, `hnsw_worker.py`) → `make_figures.py`
5. `bash run_ann.sh` (after `pip install faiss-cpu`): ANN study with FAISS IVF (nprobe 1–64) and normal/weak HNSW for all 5 models → `ann_summary.py`

The `*.sbatch` files are for a SLURM cluster; change the partition and account to yours.

Extra analysis, on any computer, after unpacking the results bundle to a folder (for example `allres/`):

```
python 2_extra_analysis/matched_accuracy.py allres          # same-accuracy comparison tables
python 2_extra_analysis/headline_figure.py allres H1_headline.png
python 2_extra_analysis/where_rules_stop.py allres R1_where_rules_stop.png
python 2_extra_analysis/speed_accuracy_figure.py allres O2_speed_accuracy.png
python 2_extra_analysis/ann_figure.py annres/ann ANN_summary.png   # after unpacking the ANN bundle to annres/
```
## References

1. Z. Chang et al. Revisiting CNNs for Trajectory Similarity Learning (ConvTraj). PVLDB 18(4), 2024.
2. C. Yang et al. SIMformer: Single-Layer Vanilla Transformer Can Learn Free-Space Trajectory Similarity. PVLDB 18(2), 2024.
3. Y. A. Malkov, D. A. Yashunin. Efficient and Robust Approximate Nearest Neighbor Search Using HNSW Graphs. IEEE TPAMI, 2020.
4. J. Johnson, M. Douze, H. Jégou. Billion-Scale Similarity Search with GPUs (FAISS). IEEE Transactions on Big Data, 2021.
5. Porto: Taxi Service Trajectory Prediction Challenge, ECML/PKDD 2015, UCI Machine Learning Repository.
6. GeoLife: Y. Zheng, X. Xie, W.-Y. Ma. IEEE Data Engineering Bulletin 33(2), 2010.