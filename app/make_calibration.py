"""Write the calibration file the Deer Finder build needs, after training the models.

Takes the settings that pretrained/deer_vs_other.py chose on the validation split
(results/deer/summary_<setup>.csv), refits the isotonic calibrator on all of
validation exactly as it does, checks that this gives the same test scores and
decisions as results/deer/predictions_test_<setup>.csv, and saves
  pretrained/outputs/ena24/deer/locked/<setup>.pkl
which app/export_models.py turns into app/models/calibration.json.

The calibration belongs to one particular set of trained weights: after
retraining, rerun deer_vs_other.py and then this script (with --force to replace
an older file).

Usage (from the repo root, with the .venv-pre python):
  python app/make_calibration.py [--setup deer_plus_species] [--force]
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pretrained"))
import common  # noqa: E402
import deer_vs_other as dv  # noqa: E402

LOCKED = common.OUT_DIR / "ena24/deer/locked"


def main():
    a = argparse.ArgumentParser(description="Write the calibration file for the Deer Finder build.")
    a.add_argument("--setup", default="deer_plus_species")
    a.add_argument("--force", action="store_true", help="replace an existing calibration file")
    args = a.parse_args()
    dst = LOCKED / f"{args.setup}.pkl"
    if dst.exists() and not args.force:
        raise SystemExit(f"{dst} already exists; use --force to replace it")

    s = pd.read_csv(dv.OUT / f"summary_{args.setup}.csv").iloc[0]
    if s.calibration != "isotonic":
        raise SystemExit("the app needs --calibration isotonic; rerun deer_vs_other.py with it")
    full, crop = s.full_runs.split(), s.crop_runs.split()
    thr, w, t = float(s.detector_thr), float(s.blend_w), float(s.deer_cutoff)

    df = common.load_index().merge(pd.read_csv(common.BOXES, dtype={"image_id": str}), on="image_id")
    df = df.sort_values(["capture_id", "frame"]).reset_index(drop=True)

    def scores(split):
        d = df[df.split == split].reset_index(drop=True)
        ids = d.image_id.to_numpy()
        p, det = dv.blend_p(d, dv.load_p_deer(full, ids), dv.load_p_deer(crop, ids), thr, w)
        return d, dv.features(d, p, det)[:, 0], det

    val, zv, _ = scores("val")
    iso = dv.IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
        zv, (val.label == "DEER").to_numpy().astype(int))

    test, zt, det = scores("test")
    q = iso.predict(zt)
    ref = pd.read_csv(dv.OUT / f"predictions_test_{args.setup}.csv",
                      dtype={"image_id": str}).set_index("image_id").loc[test.image_id]
    diff = np.abs(q - ref.p_deer.to_numpy()).max()
    same = (dv.decide(q, t, det) == ref.decision.to_numpy()).mean()
    if diff > 1e-3 or same < 1:
        raise SystemExit(f"does not match predictions_test_{args.setup}.csv (max difference {diff:.4f}, "
                         f"{same:.1%} same decisions); rerun deer_vs_other.py with the current models first")

    LOCKED.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        pickle.dump({"setup": args.setup, "full_runs": full, "crop_runs": crop, "calibration": "isotonic",
                     "detector_thr": thr, "blend_w": w, "deer_cutoff": t, "other_max": 1 - dv.CONF,
                     "require_detection": True, "isotonic": iso}, f)
    print(f"Wrote {dst}\nmatches the saved test predictions: {len(test):,} photos, all decisions the same")


if __name__ == "__main__":
    main()
