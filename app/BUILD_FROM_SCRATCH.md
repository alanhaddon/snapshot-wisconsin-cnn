# Build Deer Finder from scratch

From an empty folder to `DeerFinder.exe`, training every model yourself. The
trained weights and the exe are too large for GitHub, so this is how to make
them. Run everything from the repository root in Windows PowerShell.

**You need:** Windows, Python 3.14, Git, an NVIDIA GPU with 6 GB of memory, and
about 60 GB of free disk space. **Time:** roughly 10 hours of computing on an
RTX 4050 laptop GPU, plus the downloads. Training can run overnight.

Retrained weights will be close to ours but may not be identical, so expect
small differences in the scores.

## 1. Get the code and the environment

```powershell
git clone --branch deer-finder https://github.com/UWSP-AI-320/snapshot-wisconsin-cnn.git
cd snapshot-wisconsin-cnn
python -m venv .venv-pre
$py = ".venv-pre\Scripts\python.exe"
& $py -m pip install --no-deps -r pretrained\requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu132
& $py -m pip install pyinstaller==6.22.3
& $py -c "import torch; print(torch.cuda.is_available())"   # should print True
```

`--no-deps` is deliberate: the list is complete, and two packages disagree
about the protobuf version although they work together.

## 2. Get the training photos

Download `snapshot_wisconsin_images.tar` (14.31 GB, public domain) from the
[University of Minnesota repository](https://conservancy.umn.edu/items/91fd62ca-38ed-452c-910d-cb4de0a0edc3)
and extract it. Then point `$src` at the folder that holds the label folders
(`DEER`, `RACCOON`, ...):

```powershell
$src = "C:\path\to\snapshot_wisconsin\all"
& $py scripts\prepare_data.py --source $src
& $py scripts\tag_day_night.py
& $py scripts\check_leakage.py      # should end with LEAKAGE CHECK PASSED
```

The train/validation/test splits are already in `splits/`.

## 3. Find the animals (about 2.5 hours)

```powershell
& $py pretrained\detect.py --source $src
& $py pretrained\make_crops.py --source $src
```

The first command downloads MegaDetector v5a (about 280 MB).

## 4. Train the models (about 7 hours)

```powershell
# species models: two on crops, two on whole photos (about 3.5 h)
& $py pretrained\train_classifier.py --source $src --mode crop --epochs 15 --seed 42
& $py pretrained\train_classifier.py --source $src --mode crop --epochs 15 --seed 43
& $py pretrained\train_classifier.py --source $src --mode full --size 288 --batch-size 32 --epochs 15 --seed 42
& $py pretrained\train_classifier.py --source $src --mode full --size 288 --batch-size 32 --epochs 15 --seed 43

# deer-or-not models (about 50 min)
& $py pretrained\train_classifier.py --source $src --task deer --mode crop --epochs 10
& $py pretrained\train_classifier.py --source $src --task deer --mode full --epochs 10

# SpeciesNet, as released and fine-tuned (about 3 h)
& $py -c "import kagglehub; kagglehub.model_download('google/speciesnet/pyTorch/v4.0.3a')"
& $py pretrained\speciesnet_zeroshot.py --source $src
& $py pretrained\finetune_speciesnet.py --source $src --epochs 8 --batch-size 16
```

If the Kaggle download fails with a certificate error, see the note in
[pretrained/README.md](../pretrained/README.md).

## 5. Combine and calibrate

The first command picks the settings on the validation photos and scores the
test photos. The second saves the calibration file the app needs.

```powershell
& $py pretrained\deer_vs_other.py --name deer_plus_species --calibration isotonic --full deer_full_s42_224_e10 full_s42_288_e15 full_s43_288_e15 --crop deer_crop_s42_224_e10 crop_s42_224_e15 crop_s43_224_e15 sn_s42_320_e8 speciesnet_zs
& $py app\make_calibration.py
```

Compare your `test / all` row with ours: 522 photos called deer, 99.4% of them
right, and 68.9% of all deer photos found automatically.

This overwrites the committed result files in `results/`. Use `git diff` to see
what changed and `git restore results` to bring ours back afterwards.

## 6. Build the app

```powershell
powershell -ExecutionPolicy Bypass -File app\build_exe.ps1
```

The app is `app\dist\DeerFinder\DeerFinder.exe`. Keep the whole
`DeerFinder` folder together (about 3.7 GB).

If you retrain later, delete `app\models` and run
`app\make_calibration.py --force` before building again. Otherwise the build
reuses the old weights.

## 7. Test it on photos it has never seen

Start the app and choose a folder of your own camera-trap photos. If they are
sorted into folders by label, with deer in a folder named `deer`, the app
scores itself as it runs. See the [README](README.md).

`check_core.py` compares the app with our stored results on an unpublished
photo set, so it only runs on the project's own computer.
