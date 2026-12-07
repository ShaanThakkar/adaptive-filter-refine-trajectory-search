"""Step 3: train ConvTraj for ONE run = dataset x measure x embedding size, then save embeddings.
   python train_run.py --dataset porto --measure dtw --dim 64
Output:  data/prepared/<dataset>/model/<run>      trained model
         data/prepared/<dataset>/emb_<run>.npy     embeddings of all 10,000 trips (row i = trip i)
         data/prepared/<dataset>/train_log_<run>.txt"""
import os, json, argparse, subprocess, time
from config import PREP_DIR, CONVTRAJ_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="porto")
ap.add_argument("--measure", default="dtw")
ap.add_argument("--dim", type=int, default=64)
ap.add_argument("--epochs", type=int, default=200)     # ConvTraj authors use 200
ap.add_argument("--seed", type=int, default=666)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--force", action="store_true", help="retrain even if embeddings exist")
a = ap.parse_args()

folder = os.path.join(PREP_DIR, a.dataset)
split = json.load(open(os.path.join(folder, "split.json")))
run = f"{a.dataset}_{a.measure}_{a.dim}"
emb_path = os.path.join(folder, f"emb_{run}.npy")
if os.path.exists(emb_path) and not a.force:
    print(f"{run}: embeddings already exist ({emb_path}). Use --force to retrain."); raise SystemExit

cmd = ["python", "train.py", "--train_flag", run, "--dist_type", a.measure, "--target_size", str(a.dim),
       "--epoch_num", str(a.epochs), "--test_epoch", str(a.epochs), "--print_epoch", str(max(1, a.epochs // 20)),
       "--random_seed", str(a.seed), "--device", a.device, "--root_read_path", folder, "--root_write_path", folder]
env = dict(os.environ, CONVTRAJ_GRID_SIZE=str(split["grid_size"]))
log_path = os.path.join(folder, f"train_log_{run}.txt")
print("Running:", " ".join(cmd), flush=True)
t0 = time.time()
with open(log_path, "w") as log:
    p = subprocess.Popen(cmd, cwd=CONVTRAJ_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        log.write(line); log.flush()
        if any(k in line for k in ("Epoch", "Error", "error", "Traceback", "Saved", "Total", "Device")):
            print(line, end="", flush=True)
    p.wait()
mins = (time.time() - t0) / 60
print(f"{run}: finished in {mins:.1f} min, exit code {p.returncode}. Log: {log_path}")
json.dump({"run": run, "minutes": mins, "exit_code": p.returncode, "epochs": a.epochs, "seed": a.seed},
          open(os.path.join(folder, f"train_info_{run}.json"), "w"), indent=2)
if p.returncode != 0:
    print(open(log_path).read()[-3000:]); raise SystemExit(1)
