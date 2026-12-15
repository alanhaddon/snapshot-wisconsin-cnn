# Deer Finder (desktop demo)

A Windows app that runs the **deer + species model** on a folder of camera-trap photos
and copies the photos it identifies as deer into an output folder.

## Purpose

Deer Finder is a demonstration application. It is meant to prove the results of
our research and let other people replicate them.

The key result to replicate is that the model **works on datasets it has never
seen**. We encourage you to test that yourself, on camera-trap datasets of your
own choosing. To have the app score itself, sort your photos into folders named
by label, with the deer photos in a folder named `deer`; it then
checks its deer calls against the folder names as it runs.

## Using it

1. Start `DeerFinder.exe` (in `app\dist\DeerFinder\`). Loading the models takes
   up to a minute on first start; the top right says **Ready** when it is done.
2. **Photos folder**: the folder to scan (subfolders are included).
3. **Output folder**: where the deer photos are copied (filled in as
   `<photos folder>_deer` by default).
4. Press **Start**.

While it runs, the window shows each photo as it is scored, with the
detector's box and the verdict (green DEER, orange UNSURE, gray NOT DEER),
a progress bar, photos per second, elapsed time, time left, a speed-over-time
chart, and a strip of the deer found so far.

**Pause** stops between photos and **Resume** carries on. Progress is saved
to `results.csv` after every photo, so after **Stop**, closing the app or a crash,
pressing **Start** again with the same output folder offers to continue where it
left off (photos already done are skipped). Big folders are listed in the
background (195,067 photos take under a second), so the window never freezes.

The output folder gets every photo called deer, plus `results.csv` with each
photo's verdict, calibrated P(deer), detector confidence and time. Tick
*Also copy unsure photos* to put the in-between ones in an `unsure` subfolder.

If the photos folder is sorted into label folders (for example `DEER\`,
`BLANK\`), the app also checks its deer calls against the folder names live.

## The model

The locked **deer + species** setup (`deer_plus_species`), exactly as scored in the
project (`pretrained/deer_vs_other.py`, calibrator from
`pretrained/outputs/ena24/deer/locked/deer_plus_species.pkl`; switched from the
deer-only setup on 2026-12-13), one photo at a time at full resolution:

1. MegaDetector v5a finds the most confident animal box.
2. P(deer) from eight models, each averaged with a mirrored copy. Whole photo:
   the binary deer model and the two whole-frame ConvNeXt species models. Crop:
   the binary deer crop model, the two ConvNeXt crop models, SpeciesNet
   fine-tuned on Snapshot Wisconsin and SpeciesNet as-is.
3. If the box confidence is at least 0.5, P = the crop models' average;
   otherwise the whole-photo average.
4. Isotonic calibration; **deer** if calibrated P(deer) >= 0.95 and an animal
   was detected, **not deer** if <= 0.05, otherwise **unsure**.

`check_core.py` confirms the app gives the same decisions as the stored results
(`pretrained/outputs/subset100/results/deer_predictions.csv`): all 368 match.

Demo result on `subset100_verified_2026-12-08` (RTX 4050 laptop GPU): 368
photos in 3:18 (about 2 photos/s); 90 deer calls, all correct; 9 more deer
photos are in *unsure*. On the full new set (2,501 photos) this setup made
1,227 deer calls with 9 wrong (precision 0.993).

## Building the .exe

Starting without the trained models? Follow
[BUILD_FROM_SCRATCH.md](BUILD_FROM_SCRATCH.md), which goes from downloading the
training photos to the finished exe.

With the trained models already in place, from the repo root, with the `.venv-pre` environment (plus `pyinstaller`):

```powershell
powershell -ExecutionPolicy Bypass -File app\build_exe.ps1
```

This copies the model files into `app\models\` (`export_models.py`) and builds
`app\dist\DeerFinder\` (about 3.7 GB, mostly CUDA PyTorch). Zip that whole
folder to move it to another PC. Without an NVIDIA GPU it runs on the CPU,
much more slowly.

Other files: `deer_core.py` (the model), `deer_app.py` (the window;
`--selftest SRC OUT` runs it without clicks), `smoke_test.py` (runs the window
and saves screenshots).
