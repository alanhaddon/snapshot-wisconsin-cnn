"""Copy the Deer Finder's model files into app/models/ (git-ignored) for the app and the build.

The setup is the locked deer_plus_species one
(pretrained/outputs/ena24/deer/locked/deer_plus_species.pkl):
  convnext/<run>.pt   ConvNeXt-Tiny runs (checkpoints/pretrained/<run>/best.pt):
                      deer_full/deer_crop_s42_224_e10, full_s42/s43_288_e15, crop_s42/s43_224_e15
  sn_s42_320_e8.pt    SpeciesNet classifier fine-tuned on SW (checkpoints/pretrained)
  speciesnet/         SpeciesNet v4.0.3a always-crop classifier + label list (kagglehub cache)
  md_v5a.0.1.pt       MegaDetector v5a (megadetector's download cache)
  calibration.json    the setup's runs, settings, class names, isotonic breakpoints

Checks that the stored breakpoints reproduce the pickled calibrator exactly.
Run with the .venv-pre python: python app/export_models.py [setup]
"""

import json
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "models"
LOCKED = ROOT / "pretrained/outputs/ena24/deer/locked"
CKPT = ROOT / "checkpoints/pretrained"
SN_DIR = Path.home() / ".cache/kagglehub/models/google/speciesnet/pyTorch/v4.0.3a/1"
SN_STEM = "always_crop_99710272_22x8_v12_epoch_00148"
MD_CANDIDATES = [Path(tempfile.gettempdir()) / "megadetector_models/md_v5a.0.1.pt",
                 Path.home() / ".cache/torch/hub/checkpoints/md_v5a.0.1.pt"]


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dst)


def main():
    setup = sys.argv[1] if len(sys.argv) > 1 else "deer_plus_species"
    OUT.mkdir(exist_ok=True)
    L = pickle.load(open(LOCKED / f"{setup}.pkl", "rb"))
    assert L["setup"] == setup and L["calibration"] == "isotonic" and L["require_detection"]
    iso = L["isotonic"]
    z = np.linspace(-15, 15, 20001)
    diff = np.abs(np.interp(z, iso.X_thresholds_, iso.y_thresholds_) - iso.predict(z)).max()
    assert diff < 1e-9, diff
    runs = L["full_runs"] + L["crop_runs"]
    for run in runs:
        if run == "sn_s42_320_e8":
            copy(CKPT / run / "best.pt", OUT / "sn_s42_320_e8.pt")
        elif run != "speciesnet_zs":
            copy(CKPT / run / "best.pt", OUT / "convnext" / f"{run}.pt")
    if {"sn_s42_320_e8", "speciesnet_zs"} & set(runs):
        copy(SN_DIR / f"{SN_STEM}.pt", OUT / "speciesnet" / f"{SN_STEM}.pt")
        copy(SN_DIR / f"{SN_STEM}.labels.20260609.txt", OUT / "speciesnet" / f"{SN_STEM}.labels.txt")
    md = next((p for p in MD_CANDIDATES if p.exists()), None)
    if md is None:
        from megadetector.detection.run_detector import try_download_known_detector
        md = Path(try_download_known_detector("MDV5A"))
    copy(md, OUT / "md_v5a.0.1.pt")
    cfg = {k: L[k] for k in ("setup", "full_runs", "crop_runs", "detector_thr", "blend_w",
                             "deer_cutoff", "other_max")}
    cfg.update(classes=json.loads((ROOT / "configs/classes.json").read_text())["classes"],
               speciesnet=SN_STEM, iso_x=iso.X_thresholds_.tolist(), iso_y=iso.y_thresholds_.tolist(),
               source=f"pretrained/outputs/ena24/deer/locked/{setup}.pkl")
    (OUT / "calibration.json").write_text(json.dumps(cfg, indent=1))
    for old in ("deer_full.pt", "deer_crop.pt"):  # the earlier deer-only layout
        (OUT / old).unlink(missing_ok=True)
    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"{setup}: {len(runs)} runs, isotonic check max|diff| = {diff:.1e}, app/models {total / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
