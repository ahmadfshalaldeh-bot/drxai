"""Step 3: run the whole study plan inside one Kaggle GPU session ("Save & Run All").

* Copies finished and partial runs from previous sessions (any attached input that contains a
  'runs' folder made by this script) into /kaggle/working/runs.
* Starts one worker per visible GPU (two on "GPU T4 x2"); each worker takes the next pending run.
* Stops starting new epochs before the session budget (default 11.3 h of the 12 h limit) so that
  all state is saved; the next session resumes automatically.
* Writes runs/STATUS.csv and results_for_analysis.zip (predictions, histories, metadata; no model
  weights) every time a run finishes.

Usage:
  python run_plan.py --img_root <attached prep output>/ben512 [--budget_hours 11.3] [--smoke]
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))

MAIN = [("efficientnet_b4", "focal", "on")]
BACKBONES = [("resnet50", "focal", "on"), ("densenet121", "focal", "on")]
ABLATIONS = [("efficientnet_b4", "ce", "off"), ("efficientnet_b4", "focal", "off"), ("efficientnet_b4", "ce", "on")]


def plan():
    items = []
    for cfg in MAIN:                     # 1. primary model, all five outer folds
        items += [(*cfg, k) for k in range(5)]
    for cfg in BACKBONES:                # 2. comparison backbones, identical protocol
        items += [(*cfg, k) for k in range(5)]
    for k in range(5):                   # 3. imbalance ablations, fold by fold
        items += [(*cfg, k) for cfg in ABLATIONS]
    return items


def name_of(bb, loss, smp, k, smoke):
    return f"{bb}__{loss}__sampler-{smp}__outer{k}" + ("__SMOKE" if smoke else "")


def import_previous(runs_dir, inputs="/kaggle/input"):
    n = 0
    for prev in glob.glob(os.path.join(inputs, "**", "runs"), recursive=True):
        if os.path.abspath(prev) == os.path.abspath(runs_dir):
            continue
        for rd in glob.glob(os.path.join(prev, "*__outer*")):
            dst = os.path.join(runs_dir, os.path.basename(rd))
            src_done = os.path.exists(os.path.join(rd, "DONE"))
            if os.path.exists(os.path.join(dst, "DONE")):
                continue
            if os.path.exists(dst) and not src_done:
                # keep whichever partial run is further along
                def ep(d):
                    try:
                        import pandas as pd
                        return len(pd.read_csv(os.path.join(d, "history.csv")))
                    except Exception:
                        return -1
                if ep(dst) >= ep(rd):
                    continue
                shutil.rmtree(dst)
            elif os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(rd, dst)
            n += 1
    print(f"Imported {n} run folders from previous sessions", flush=True)


def write_status(runs_dir, items, smoke):
    import pandas as pd
    rows = []
    for bb, loss, smp, k in items:
        nm = name_of(bb, loss, smp, k, smoke); d = os.path.join(runs_dir, nm)
        done = os.path.exists(os.path.join(d, "DONE"))
        ep = 0
        if os.path.exists(os.path.join(d, "history.csv")):
            try:
                ep = len(pd.read_csv(os.path.join(d, "history.csv")))
            except Exception:
                pass
        rows.append({"run": nm, "status": "done" if done else ("partial" if ep else "pending"), "epochs_logged": ep})
    st = pd.DataFrame(rows); st.to_csv(os.path.join(runs_dir, "STATUS.csv"), index=False)
    return st


def package(runs_dir, out_zip):
    tmp = out_zip + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in glob.glob(os.path.join(runs_dir, "**", "*"), recursive=True):
            if os.path.isfile(p) and not p.endswith((".pt", ".tmp")):
                z.write(p, os.path.relpath(p, os.path.dirname(runs_dir)))
    os.replace(tmp, out_zip)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--runs_dir", default="/kaggle/working/runs")
    ap.add_argument("--budget_hours", type=float, default=11.3)
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end check: 2 runs, 240 images, 1 epoch")
    ap.add_argument("--only", default="", help="comma-separated substrings; run only matching runs")
    a = ap.parse_args()

    t_start = time.time(); deadline = t_start + a.budget_hours * 3600
    os.makedirs(a.runs_dir, exist_ok=True)
    import_previous(a.runs_dir)
    for c in glob.glob(os.path.join(a.runs_dir, "*", "CLAIM")):
        os.remove(c)  # claims from earlier sessions are stale

    items = plan()
    if a.smoke:
        items = [("efficientnet_b4", "focal", "on", 0), ("resnet50", "ce", "off", 1)]
    if a.only:
        keys = a.only.split(",")
        items = [it for it in items if any(k in name_of(*it, a.smoke) for k in keys)]

    try:
        import torch
        ngpu = max(torch.cuda.device_count(), 1)
    except Exception:
        ngpu = 1
    cpu = os.cpu_count() or 2
    workers_per_run = max(1, cpu // ngpu)
    print(f"GPUs: {ngpu}; dataloader workers per run: {workers_per_run}; runs in plan: {len(items)}", flush=True)
    lock = threading.Lock()
    zip_path = os.path.join(os.path.dirname(a.runs_dir), "results_for_analysis.zip")

    def claim():
        with lock:
            for it in items:
                d = os.path.join(a.runs_dir, name_of(*it, a.smoke)); os.makedirs(d, exist_ok=True)
                if os.path.exists(os.path.join(d, "DONE")) or os.path.exists(os.path.join(d, "CLAIM")) or os.path.exists(os.path.join(d, "FAILED_TWICE")):
                    continue
                open(os.path.join(d, "CLAIM"), "w").close()
                return it
        return None

    def worker(gpu):
        while time.time() < deadline - 1800:
            it = claim()
            if it is None:
                return
            bb, loss, smp, k = it; nm = name_of(*it, a.smoke); d = os.path.join(a.runs_dir, nm)
            cmd = [sys.executable, os.path.join(HERE, "train_nested.py"), "--img_root", a.img_root, "--runs_dir", a.runs_dir,
                   "--outer", str(k), "--backbone", bb, "--loss", loss, "--sampler", smp, "--workers", str(workers_per_run),
                   "--deadline", str(deadline)]
            if a.smoke:
                cmd += ["--limit", "240", "--epochs", "1", "--batch_size", "8"]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            print(f"[GPU {gpu}] start {nm}", flush=True)
            with open(os.path.join(d, "log.txt"), "a") as log:
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            print(f"[GPU {gpu}] {nm} exit code {rc}", flush=True)
            if rc not in (0, 3):
                fails = os.path.join(d, "FAILED_ONCE")
                if os.path.exists(fails):
                    open(os.path.join(d, "FAILED_TWICE"), "w").close()
                else:
                    open(fails, "w").close()
                    os.remove(os.path.join(d, "CLAIM"))  # allow one retry
                print(open(os.path.join(d, "log.txt")).read()[-3000:], flush=True)
            with lock:
                write_status(a.runs_dir, items, a.smoke); package(a.runs_dir, zip_path)
            if rc == 3:
                return  # session deadline reached

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(ngpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    st = write_status(a.runs_dir, items, a.smoke); package(a.runs_dir, zip_path)
    print(st.to_string(index=False), flush=True)
    print(f"Session used {(time.time() - t_start)/3600:.2f} h. Done: {(st.status == 'done').sum()}/{len(st)}", flush=True)
    json.dump({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "done": int((st.status == "done").sum()), "total": len(st)},
              open(os.path.join(a.runs_dir, "SESSION.json"), "w"))


if __name__ == "__main__":
    main()
