# Reproducing the results

Run every command from the repository root with the right environment
active. Commands are for Windows PowerShell, which is what the project was
run on. Times are for an RTX 4050 laptop GPU (6 GB).

There are three environments:

| Environment | Used for | Set-up |
| --- | --- | --- |
| `.venv` | Data preparation, evaluation, figures (CPU is enough) | `python -m pip install -r requirements.txt` |
| `.venv-gpu` | Training the from-scratch models | CUDA PyTorch, see [pipeline.md](pipeline.md#local-gpu) |
| `.venv-pre` | Pretrained pipeline only | See section 3 |

## 1. Data

1. Download `snapshot_wisconsin_images.tar` (14.31 GB) from the University of
   Minnesota repository linked in the project brief. `meta_data.tar.gz` is
   only needed to group by camera site, which the reported results do not do.
2. Extract it. Images sit in one folder per class, for example
   `snapshot_wisconsin/all/DEER/2007873_0.jpeg`. The folder name is the label,
   and the file name is `<capture_id>_<frame>`.
3. Prepare the working set, tag day and night, build the splits and check them:

```powershell
python scripts/prepare_data.py --source "C:/path/to/snapshot_wisconsin/all" --dry-run   # class counts only
python scripts/prepare_data.py --source "C:/path/to/snapshot_wisconsin/all"
python scripts/tag_day_night.py
python scripts/make_splits.py
python scripts/check_leakage.py
```

This writes `data/processed/images_128.npy` (51,377 images, about 2.5 GB),
`data/processed/index.csv` and `configs/classes.json`. The sampling seed is
fixed, so the output is the same on every machine. `splits/` is committed, so
`make_splits.py` should reproduce it exactly. `check_leakage.py` exits with an
error if any capture event appears in two splits.

Optional checks:

```powershell
python scripts/tag_day_night.py --score-check   # after filling human_tag in results/daynight_check.csv
python scripts/smoke_test.py --max-batches 40   # one quick epoch of B0
```

## 2. From-scratch models (graded results)

Each script runs its default seeds when `--seed` is left out: 42, 43, 44 for
B0 and 42, 43 for the ablations. A run takes about 17 to 18 minutes on the GPU
and resumes from `checkpoints/` if interrupted. Each run appends a row to
`results/runs.csv` and writes `results/predictions/<run>.csv` and
`results/history/<run>.csv`.

```powershell
# RQ1: B0 on both splits (6 runs)
python scripts/run_b0.py --split grouped
python scripts/run_b0.py --split random

# RQ3: ablations on the grouped split (2 seeds each, 16 runs)
python scripts/run_a1.py --blocks 3
python scripts/run_a1.py --blocks 6
python scripts/run_a2.py
python scripts/run_a3.py --resolution 64
python scripts/run_a3.py --resolution 96
python scripts/run_a4.py --augmentation none
python scripts/run_a4.py --augmentation grayscale
python scripts/run_a5.py
```

Then build every table and figure from the saved predictions, with no retraining:

```powershell
python scripts/evaluate.py           # results/summary.csv, rq2.csv, per_class.csv, confusion/
python scripts/generate_figures.py   # figures/fig1..fig5, tables, error gallery
python scripts/make_error_gallery.py # figures/error_gallery/gallery.png, results/error_gallery.csv
                                     # (add --images-root <folder with LABEL/image_id.jpeg> if data/processed is missing)
```

`scripts/rescore_test.py` rewrites the prediction files from saved
checkpoints and checks they match `runs.csv`.

### Label audit

```powershell
python scripts/make_audit_sample.py --source "C:/path/to/snapshot_wisconsin/all"
```

This writes blind sheets to `results/audit/`. Once the CSVs are filled in,
`scripts/evaluate.py` also scores the audit.

## 3. Pretrained pipeline (outside the course rules)

To build the Deer Finder app from these models, follow
[app/BUILD_FROM_SCRATCH.md](../app/BUILD_FROM_SCRATCH.md) instead. This section
needs `data/processed/index.csv` from section 1.

```powershell
python -m venv .venv-pre
.venv-pre/Scripts/python -m pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132
.venv-pre/Scripts/python -m pip install megadetector timm pandas scikit-learn matplotlib
```

`pretrained/requirements.lock.txt` lists the exact versions. Then:

```powershell
# detector and crops (detection ~2.5 h)
.venv-pre/Scripts/python pretrained/detect.py
.venv-pre/Scripts/python pretrained/make_crops.py

# ConvNeXt crop and whole-frame models, seeds 42 and 43
.venv-pre/Scripts/python pretrained/train_classifier.py --mode crop --epochs 15 --seed 42
.venv-pre/Scripts/python pretrained/train_classifier.py --mode crop --epochs 15 --seed 43
.venv-pre/Scripts/python pretrained/train_classifier.py --mode full --size 288 --batch-size 32 --epochs 15 --seed 42
.venv-pre/Scripts/python pretrained/train_classifier.py --mode full --size 288 --batch-size 32 --epochs 15 --seed 43

# SpeciesNet, zero-shot and fine-tuned (needs kagglehub and onnx2torch)
.venv-pre/Scripts/python -c "import kagglehub; kagglehub.model_download('google/speciesnet/pyTorch/v4.0.3a')"
.venv-pre/Scripts/python pretrained/speciesnet_zeroshot.py
.venv-pre/Scripts/python pretrained/finetune_speciesnet.py --epochs 8 --batch-size 16

# final ensemble sn_all (thresholds picked on validation inside evaluate.py)
.venv-pre/Scripts/python pretrained/evaluate.py --name sn_all --tta --full full_s42_288_e15 full_s43_288_e15 --crop sn_s42_320_e8 speciesnet_zs crop_s42_224_e15 crop_s43_224_e15
```

Outputs: `results/pretrained/summary_sn_all.csv`, `per_class_sn_all.csv`,
`predictions_test_sn_all.csv`. Read `pretrained/README.md` before installing
`onnx2torch`, which upgrades protobuf.

### Deer against other

```powershell
.venv-pre/Scripts/python pretrained/deer_vs_other.py --name species_models --calibration isotonic --full full_s42_288_e15 full_s43_288_e15 --crop crop_s42_224_e15 crop_s43_224_e15 sn_s42_320_e8 speciesnet_zs
```

Outputs go to `results/deer/`.

## 4. External datasets

### ENA24

```powershell
# rebuild the index from the downloaded metadata and images
python datasets/ena24/build_ena24_index.py ena24.json configs/classes.json datasets/ena24 --images <unzipped folder>
```

The images and metadata come from LILA's public bucket; the URLs and hashes
are in `datasets/ena24/README.md`. The scripts that ran `sn_all` on ENA24 are
not committed yet. They are on the training laptop in
`pretrained/outputs/ena24/code/`.

### Unpublished dataset

Follow the protocol in [external_validation.md](external_validation.md#3-unpublished-dataset-pending).
Keep the images out of GitHub.

## Ground rules

- Never pick a model, threshold or ensemble by its test score.
- Run `check_leakage.py` before trusting any result.
- External datasets are test sets only.
- Weights, images and cached probabilities are git-ignored. Copy them between
  machines by hand; they are not in GitHub.
