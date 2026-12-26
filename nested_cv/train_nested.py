"""Step 2: one training run of the nested group-aware protocol.

For outer fold k (the untouched test fold), the inner validation fold is (k + 1) mod 5 and the
remaining three folds are used for weight fitting. The inner validation fold alone drives
ReduceLROnPlateau, early stopping and checkpoint selection (macro-F1). The outer test fold is
predicted once, with the selected checkpoint, after training has finished. The run also predicts
the inner validation fold (used later to fit calibration maps and referral thresholds) and every
external set given with --external.

Each run is resumable: optimizer, scheduler, scaler, RNG and early-stopping state are saved after
every epoch, so a run interrupted by the 12-hour session limit continues where it stopped.

Usage:
  python train_nested.py --img_root /kaggle/input/<prep-output>/ben512 --outer 0 \
      --backbone efficientnet_b4 --loss focal --sampler on --runs_dir /kaggle/working/runs \
      [--external aptos] [--epochs 20 --patience 4] [--limit 200 --epochs 1]   # smoke test
"""
import argparse
import json
import os
import platform
import shutil
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def run_name(a):
    return f"{a.backbone}__{a.loss}__sampler-{a.sampler}__outer{a.outer}"


def load_split_frames(a):
    folds = pd.read_csv(a.folds)
    folds["path"] = [os.path.join(a.img_root, "eyepacs", f"{i}.jpeg") for i in folds.image_id]
    inner = (a.outer + 1) % 5
    test = folds[folds.fold == a.outer].copy()
    val = folds[folds.fold == inner].copy()
    train = folds[~folds.fold.isin([a.outer, inner])].copy()
    if a.limit:
        rs = np.random.RandomState(a.seed)
        train = train.sample(min(a.limit, len(train)), random_state=rs)
        val = val.sample(min(a.limit // 2, len(val)), random_state=rs)
        test = test.sample(min(a.limit // 2, len(test)), random_state=rs)
    # group-disjointness check (filename-derived groups)
    for x, y, nm in ((train, val, "train/val"), (train, test, "train/test"), (val, test, "val/test")):
        assert not set(x.subject_id) & set(y.subject_id), f"group overlap {nm}"
    ext = {}
    for name in a.external:
        man = os.path.join(a.img_root, f"{name}_manifest.csv")
        if not os.path.exists(man):
            print(f"[warn] external set {name}: {man} not found, skipped", flush=True)
            continue
        d = pd.read_csv(man)
        d = d[d.ok.astype(bool)].copy()
        d["path"] = [os.path.join(a.img_root, name, f"{i}.jpeg") for i in d.image_id.astype(str)]
        if a.limit:
            d = d.head(a.limit // 2)
        ext[name] = d[["image_id", "label", "path"]]
    return train, val, test, ext, inner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--folds", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "fold_assignments.csv"))
    ap.add_argument("--runs_dir", default="/kaggle/working/runs")
    ap.add_argument("--outer", type=int, required=True)
    ap.add_argument("--backbone", default="efficientnet_b4", choices=common.BACKBONES)
    ap.add_argument("--loss", default="focal", choices=["focal", "ce"])
    ap.add_argument("--sampler", default="on", choices=["on", "off"])
    ap.add_argument("--external", nargs="*", default=["aptos"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: subsample images")
    ap.add_argument("--deadline", type=float, default=0, help="unix time; stop cleanly before it")
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, WeightedRandomSampler

    name = run_name(a) + ("__SMOKE" if a.limit else "")
    rdir = os.path.join(a.runs_dir, name)
    os.makedirs(rdir, exist_ok=True)
    if os.path.exists(os.path.join(rdir, "DONE")):
        print(f"{name}: already done", flush=True)
        return 0

    common.seed_everything(a.seed + a.outer)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train, val, test, ext, inner = load_split_frames(a)
    Fundus = common.make_dataset_class()
    train_tf, eval_tf = common.get_transforms()
    ds_train = Fundus(train, train_tf)
    if a.sampler == "on":
        counts = train.label.value_counts().sort_index().reindex(range(5), fill_value=1).values
        w = (1.0 / counts)[train.label.values]
        gen = torch.Generator().manual_seed(a.seed + a.outer)
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(w), replacement=True, generator=gen)
        dl_train = DataLoader(ds_train, batch_size=a.batch_size, sampler=sampler, num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)
    else:
        gen = torch.Generator().manual_seed(a.seed + a.outer)
        dl_train = DataLoader(ds_train, batch_size=a.batch_size, shuffle=True, generator=gen, num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)

    def eval_loader(df):
        return DataLoader(Fundus(df, eval_tf), batch_size=a.batch_size * 2, shuffle=False, num_workers=a.workers, pin_memory=True)

    dl_val = eval_loader(val)

    model, weights_name = common.create_model(a.backbone)
    model = model.to(dev).to(memory_format=torch.channels_last)
    crit = common.make_focal_loss()(1.0, 2.0) if a.loss == "focal" else nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    state_p, best_p, hist_p = (os.path.join(rdir, f) for f in ("last_state.pt", "best_model.pt", "history.csv"))
    start_epoch, best, bad, history = 1, -1.0, 0, []
    if os.path.exists(state_p):
        st = torch.load(state_p, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"]); gen.set_state(st["gen"]); torch.set_rng_state(st["torch_rng"])
        np.random.set_state(st["np_rng"])
        if torch.cuda.is_available() and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        start_epoch, best, bad, history = st["epoch"] + 1, st["best"], st["bad"], st["history"]
        if bad >= a.patience:
            start_epoch = a.epochs + 1  # training had already finished; go straight to predictions
        print(f"{name}: resuming at epoch {start_epoch} (best inner-val macro-F1 {best:.4f})", flush=True)

    def predict(dl, amp):
        model.eval(); probs = []; idx = []
        with torch.inference_mode():
            for x, _, i in dl:
                x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
                with torch.autocast("cuda", enabled=amp and dev.type == "cuda"):
                    lo = model(x)
                probs.append(torch.softmax(lo.float(), 1).cpu().numpy()); idx.append(i.numpy())
        P = np.concatenate(probs); I = np.concatenate(idx)
        out = np.zeros_like(P); out[I] = P
        return out

    t_run = time.time()
    stopped_by_deadline = False
    for epoch in range(start_epoch, a.epochs + 1):
        if a.deadline and time.time() > a.deadline - 1.5 * max([h["epoch_seconds"] for h in history] or [0]) - 900:
            stopped_by_deadline = True
            print(f"{name}: stopping before epoch {epoch} to respect the session deadline", flush=True)
            break
        t0 = time.time(); model.train(); tot, n = 0.0, 0
        for x, y, _ in dl_train:
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last); y = y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * x.size(0); n += x.size(0)
        t_train = time.time() - t0
        P = predict(dl_val, amp=True)
        yv = val.label.values; pv = P.argmax(1)
        m = common.quick_metrics(yv, pv, P)
        sched.step(m["macro_f1"])
        improved = m["macro_f1"] > best
        if improved:
            best, bad = m["macro_f1"], 0
            torch.save(model.state_dict(), best_p)
        else:
            bad += 1
        rec = {"epoch": epoch, "train_loss": tot / max(n, 1), "inner_val_nll": m["nll"], "inner_val_acc": m["acc"],
               "inner_val_bal_acc": m["bal_acc"], "inner_val_macro_f1": m["macro_f1"], "inner_val_qwk": m["qwk"],
               "lr": opt.param_groups[0]["lr"], "train_seconds": t_train, "epoch_seconds": time.time() - t0,
               "best_so_far": best, "improved": improved,
               "gpu_peak_mem_gb": (torch.cuda.max_memory_allocated() / 1e9) if dev.type == "cuda" else 0.0}
        history.append(rec)
        pd.DataFrame(history).to_csv(hist_p, index=False)
        print(f"{name} ep{epoch:02d} loss {rec['train_loss']:.4f} | inner-val F1 {m['macro_f1']:.4f} QWK {m['qwk']:.4f} "
              f"| lr {rec['lr']:.1e} | {rec['epoch_seconds']/60:.1f} min{' *' if improved else ''}", flush=True)
        st = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
              "gen": gen.get_state(), "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state(),
              "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
              "epoch": epoch, "best": best, "bad": bad, "history": history}
        torch.save(st, state_p + ".tmp"); os.replace(state_p + ".tmp", state_p)
        if bad >= a.patience:
            print(f"{name}: early stopping after epoch {epoch}", flush=True)
            break
    if stopped_by_deadline:
        return 3  # incomplete; resumed in the next session

    # ---- final predictions with the selected checkpoint (standard precision, as archived stageC)
    model.load_state_dict(torch.load(best_p, map_location=dev, weights_only=True))
    t_pred = time.time()
    sets = {"inner_val": val, "outer_test": test, **{f"external_{k}": v for k, v in ext.items()}}
    for split, df in sets.items():
        P = predict(eval_loader(df), amp=False)
        out = pd.DataFrame({"image_id": df.image_id.values, "label": df.label.values, "pred": P.argmax(1)})
        for c in range(5):
            out[f"prob_class_{c}"] = P[:, c]
        out["split"], out["outer_fold"], out["run"] = split, a.outer, name
        out.to_csv(os.path.join(rdir, f"pred_{split}.csv"), index=False)
        print(f"{name}: {split} n={len(out)} " + " ".join(f"{k}={v:.4f}" for k, v in common.quick_metrics(df.label.values, P.argmax(1), P).items()), flush=True)

    best_epoch = int(pd.DataFrame(history).query("improved").epoch.max())
    meta = {
        "run": name, "protocol": "nested group-aware: outer test fold untouched; inner validation fold for LR schedule, early stopping and checkpoint selection",
        "outer_test_fold": a.outer, "inner_val_fold": inner, "train_folds": sorted(set(range(5)) - {a.outer, inner}),
        "n_train": len(train), "n_inner_val": len(val), "n_outer_test": len(test), "external": {k: len(v) for k, v in ext.items()},
        "backbone": a.backbone, "pretrained_weights": weights_name, "loss": a.loss, "focal_alpha": 1.0, "focal_gamma": 2.0,
        "sampler": a.sampler, "input": "512x512x3, Ben-Graham preprocessed, ImageNet mean/std normalisation (train and eval)",
        "optimizer": "AdamW", "lr": a.lr, "weight_decay": a.weight_decay, "scheduler": "ReduceLROnPlateau(max, factor 0.5, patience 2) on inner-val macro-F1",
        "batch_size": a.batch_size, "max_epochs": a.epochs, "early_stopping_patience": a.patience, "epochs_run": len(history),
        "best_epoch": best_epoch, "best_inner_val_macro_f1": best, "amp_training": dev.type == "cuda", "inference_precision": "float32",
        "seed": a.seed + a.outer, "smoke_test": bool(a.limit),
        "train_wallclock_seconds": float(sum(h["epoch_seconds"] for h in history)), "prediction_seconds": time.time() - t_pred,
        "best_model_sha256": common.sha256_file(best_p),
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "torchvision": __import__("torchvision").__version__, "albumentations": __import__("albumentations").__version__,
                "opencv": __import__("cv2").__version__, "numpy": np.__version__, "pandas": pd.__version__,
                "sklearn": __import__("sklearn").__version__, "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "platform": platform.platform()},
    }
    json.dump(meta, open(os.path.join(rdir, "run_meta.json"), "w"), indent=2)
    if os.path.exists(state_p):
        os.remove(state_p)  # keep only best_model.pt
    open(os.path.join(rdir, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"{name}: DONE in {(time.time() - t_run)/3600:.2f} h", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
