"""Step 1 (Kaggle CPU notebook, no GPU quota): find and preprocess the images.

Finds the 35,126 EyePACS/Kaggle-2015 training images and the APTOS 2019 training images in
whatever Kaggle inputs are attached (searched by file name, any common extension), applies the
archived preprocessing (crop tol 7, 512 x 512, Ben-Graham 4I - 4G + 128) and writes JPEGs to
OUT/eyepacs/<image_id>.jpeg and OUT/aptos/<id_code>.jpeg, plus manifests with source path,
original size and the grayscale standard deviation used by the quality-control rule.

Usage:
  python prep_images.py --inputs /kaggle/input --out /kaggle/working/ben512 \
      --folds fold_assignments.csv [--workers 4] [--limit N]
"""
import argparse
import concurrent.futures as cf
import os
import re
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ben_preprocess  # noqa: E402

EXTS = (".jpeg", ".jpg", ".png", ".tif", ".tiff")


def index_files(root, wanted, skip_dirs=()):
    """Map stem -> path for files under root whose stem is in `wanted`.
    If a stem occurs more than once (several attached copies), prefer the largest file."""
    found = {}
    for dp, dn, fn in os.walk(root):
        parts = [p.lower() for p in dp.split(os.sep)]
        if any(re.search(r"\b%s\b" % s, p) for s in skip_dirs for p in parts):
            continue
        for f in fn:
            stem, ext = os.path.splitext(f)
            if ext.lower() in EXTS and stem in wanted:
                p = os.path.join(dp, f)
                if stem not in found or os.path.getsize(p) > os.path.getsize(found[stem]):
                    found[stem] = p
    return found


def find_aptos_labels(root):
    for dp, dn, fn in os.walk(root):
        for f in fn:
            if f.lower().endswith(".csv") and "test" not in f.lower():
                p = os.path.join(dp, f)
                try:
                    d = pd.read_csv(p, nrows=5)
                except Exception:
                    continue
                if {"id_code", "diagnosis"} <= set(d.columns):
                    return p
    return None


def work(args):
    src, dst = args
    try:
        img = cv2.imread(src)
        if img is None:
            return src, False, None, None, None
        h, w = img.shape[:2]
        sd = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).std())
        ok = os.path.exists(dst) or ben_preprocess(src, dst)
        return src, ok, w, h, sd
    except Exception as e:  # keep going, report later
        print("ERROR", src, e, flush=True)
        return src, False, None, None, None


def run(jobs, workers):
    out = []
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(work, jobs, chunksize=32)):
            out.append(r)
            if (i + 1) % 2000 == 0:
                print(f"  {i + 1}/{len(jobs)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/ben512")
    ap.add_argument("--folds", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "fold_assignments.csv"))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only first N images per dataset")
    a = ap.parse_args()

    folds = pd.read_csv(a.folds)
    ids = folds.image_id.astype(str).tolist()
    os.makedirs(os.path.join(a.out, "eyepacs"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "aptos"), exist_ok=True)

    # ---- EyePACS / Kaggle 2015 training images
    print("Indexing EyePACS images ...", flush=True)
    found = index_files(a.inputs, set(ids), skip_dirs=("aptos", "test"))
    missing = [i for i in ids if i not in found]
    print(f"EyePACS: found {len(found)} of {len(ids)} images; missing {len(missing)}", flush=True)
    if missing:
        pd.Series(missing, name="image_id").to_csv(os.path.join(a.out, "eyepacs_missing.csv"), index=False)
    sel = [i for i in ids if i in found]
    if a.limit:
        sel = sel[: a.limit]
    jobs = [(found[i], os.path.join(a.out, "eyepacs", f"{i}.jpeg")) for i in sel]
    res = run(jobs, a.workers)
    m = pd.DataFrame(res, columns=["source_path", "ok", "orig_width", "orig_height", "orig_gray_sd"])
    m.insert(0, "image_id", sel)
    m = m.merge(folds[["image_id", "label", "subject_id", "eye_side", "fold"]], on="image_id", how="left")
    m.to_csv(os.path.join(a.out, "eyepacs_manifest.csv"), index=False)
    print(f"EyePACS preprocessed OK: {int(m.ok.sum())}/{len(m)}", flush=True)

    # ---- APTOS 2019 training images (external test set)
    lab = find_aptos_labels(a.inputs)
    if lab is None:
        print("APTOS train.csv not found: attach the 'aptos2019-blindness-detection' competition data.", flush=True)
    else:
        ap_df = pd.read_csv(lab)
        ap_df["id_code"] = ap_df.id_code.astype(str)
        afound = index_files(a.inputs, set(ap_df.id_code), skip_dirs=("test", "test_images"))
        print(f"APTOS: {len(afound)} of {len(ap_df)} images found (labels: {lab})", flush=True)
        asel = [i for i in ap_df.id_code if i in afound]
        if a.limit:
            asel = asel[: a.limit]
        ajobs = [(afound[i], os.path.join(a.out, "aptos", f"{i}.jpeg")) for i in asel]
        ares = run(ajobs, a.workers)
        am = pd.DataFrame(ares, columns=["source_path", "ok", "orig_width", "orig_height", "orig_gray_sd"])
        am.insert(0, "image_id", asel)
        am = am.merge(ap_df.rename(columns={"id_code": "image_id", "diagnosis": "label"}), on="image_id", how="left")
        am.to_csv(os.path.join(a.out, "aptos_manifest.csv"), index=False)
        print(f"APTOS preprocessed OK: {int(am.ok.sum())}/{len(am)}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
