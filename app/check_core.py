"""Check the app's model against the evaluated pipeline's stored decisions.

Runs deer_core.DeerModel on the 368 photos of the verified subset
(~/Downloads/combinedFiltered/subset100_verified_2026-12-08) and compares each
decision and calibrated P(deer) with pretrained/outputs/subset100/results/
deer_predictions.csv for the same setup (calibration.json's "setup").

Usage: python app/check_core.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deer_core  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = Path.home() / "Downloads/combinedFiltered/subset100_verified_2026-12-08"
REF = ROOT / "pretrained/outputs/subset100/results/deer_predictions.csv"


def main():
    m = deer_core.DeerModel()
    setup = m.cfg["setup"]
    sub = pd.read_csv(SRC / "subset_index.csv")
    ref = pd.read_csv(REF)
    ref = ref[ref.setup == setup].set_index("image_id").loc[sub.image_id]
    rows, t0 = [], time.time()
    for f in sub.file:
        r = m.predict(SRC / f)
        rows.append(dict(p_deer_app=r.p_deer, decision_app=r.decision, md_conf=r.md_conf))
    dt = time.time() - t0
    d = pd.concat([sub[["image_id", "label"]].reset_index(drop=True), pd.DataFrame(rows),
                   ref[["p_deer", "decision"]].reset_index(drop=True)], axis=1)
    print(f"{setup}: {len(d)} photos in {dt:.0f}s ({len(d) / dt:.2f} photos/s)")
    print(f"decision agreement {(d.decision == d.decision_app).mean():.3f}, "
          f"calibrated P(deer) max|diff| {np.abs(d.p_deer - d.p_deer_app).max():.4f}")
    print(pd.crosstab(d.decision, d.decision_app, rownames=["stored"], colnames=["app"]))
    y = d.label == "DEER"
    dd = d.decision_app
    print(f"app: deer calls {int((dd == 'deer').sum())}, right {int(((dd == 'deer') & y).sum())}, "
          f"unsure {int((dd == 'review').sum())} (deer {int(((dd == 'review') & y).sum())}), deer photos {int(y.sum())}")
    d.to_csv(Path(__file__).resolve().parent / "check_core_results.csv", index=False)


if __name__ == "__main__":
    main()
