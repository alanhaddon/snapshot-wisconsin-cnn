"""Deer model for the desktop demo: the locked "deer_plus_species" setup.

Same steps, settings and weights as the evaluated pipeline
(pretrained/deer_vs_other.py with the calibrator locked in
pretrained/outputs/ena24/deer/locked/deer_plus_species.pkl), applied to one photo
at a time, each photo its own trigger, at full resolution:

 1. MegaDetector v5a (threshold 0.05) finds the most confident animal box.
 2. P(deer) from every run, each the mean of the plain and mirrored input:
      whole frame  deer_full_s42_224_e10 (binary), full_s42/s43_288_e15 (15-class,
                   deer column)
      crop         deer_crop_s42_224_e10 (binary), crop_s42/s43_224_e15 (15-class,
                   blank never predicted), sn_s42_320_e8 (SpeciesNet fine-tuned,
                   tight crop 320 px), speciesnet_zs (SpeciesNet as-is, tight crop
                   480 px, its labels pooled into our classes)
    Crop runs are scored whenever there is any box. Whole-frame P = mean of the
    whole-frame runs, crop P = mean of the crop runs.
 3. If the box confidence is >= detector_thr: P = blend_w * crop + (1 - blend_w) *
    whole frame, otherwise P = whole frame (deer_plus_species: thr 0.5, w 1.0).
 4. Isotonic calibration of logit(P) (fitted on Snapshot Wisconsin validation).
 5. Decision: "deer" if calibrated P >= deer_cutoff and the detector found an
    animal; "other" if calibrated P <= 0.05; otherwise "review" (unsure).

Which runs, the settings and the calibrator (as breakpoints, so no scikit-learn)
come from models/calibration.json, written by export_models.py.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from torchvision.transforms import v2

ImageFile.LOAD_TRUNCATED_IMAGES = True  # some camera-trap JPEGs are truncated

MODEL_NAME = "convnext_tiny.in12k_ft_in1k"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MD_THRESHOLD = 0.05  # as pretrained/detect.py
MD_ANIMAL = "1"
EPS = 1e-6
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SN_RUNS = ("sn_s42_320_e8", "speciesnet_zs")
# speciesnet_zeroshot.MAP: our class -> SpeciesNet taxonomy level and value
SN_MAP = {"DEER": ("genus", "odocoileus"), "ELK": ("genus", "cervus"),
          "RACCOON": ("genus", "procyon"), "TURKEY": ("genus", "meleagris"),
          "COTTONTAIL": ("genus", "sylvilagus"), "SNOWSHOEHARE": ("genus", "lepus"),
          "COYOTE": ("genus", "canis"), "FOXGRAY": ("genus", "urocyon"),
          "FOXRED": ("genus", "vulpes"), "BEAR": ("genus", "ursus"),
          "OPOSSUM": ("genus", "didelphis"), "PORCUPINE": ("family", "erethizontidae"),
          "BOBCAT": ("genus", "lynx"), "SQUIRRELSANDCHIPMUNKS": ("family", "sciuridae")}


def models_dir() -> Path:
    """models/ next to this file, or inside the PyInstaller bundle."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / "models"


def crop_box(img, box, pad=0.15, min_px=32):
    """Padded square crop around a normalised (x, y, w, h) box (pretrained/make_crops.py)."""
    W, H = img.size
    x, y, w, h = box
    cx, cy = (x + w / 2) * W, (y + h / 2) * H
    side = max(w * W, h * H, min_px) * (1 + 2 * pad)
    side = min(side, max(W, H))
    left = int(round(min(max(cx - side / 2, 0), W - side)))
    top = int(round(min(max(cy - side / 2, 0), H - side)))
    return img.crop((left, top, left + int(side), top + int(side)))


def tight_crop_ft(img, box):
    """finetune_speciesnet.Crops (eval)."""
    W, H = img.size
    x, y, w, h = box
    l, t = max(int(x * W), 0), max(int(y * H), 0)
    r, b = min(int((x + w) * W), W), min(int((y + h) * H), H)
    return img.crop((l, t, max(r, l + 1), max(b, t + 1)))


def tight_crop_zs(img, box):
    """speciesnet_zeroshot.SNCrops."""
    W, H = img.size
    x, y, w, h = box
    l, t = int(x * W), int(y * H)
    return img.crop((l, t, l + max(int(w * W), 1), t + max(int(h * H), 1)))


@dataclass
class Result:
    md_conf: float          # best animal box confidence (0 if none)
    box: tuple | None       # that box, normalised (x, y, w, h)
    p_full: float
    p_crop: float | None
    p_raw: float            # blended P(deer) before calibration
    p_deer: float           # calibrated P(deer)
    decision: str           # "deer", "review" or "other"


class Grouped(torch.nn.Module):
    """finetune_speciesnet.Grouped: SpeciesNet logits pooled into our animal classes."""

    def __init__(self, net, M):
        super().__init__()
        self.net = net
        self.register_buffer("logM", torch.log(M))

    def forward(self, x):
        z = self.net(x).float()
        return torch.logsumexp(z[:, :, None] + self.logM[None], dim=1)


class DeerModel:
    def __init__(self, device=None, log=print):
        from megadetector.detection.run_detector import load_detector

        d = models_dir()
        self.cfg = json.loads((d / "calibration.json").read_text())
        self.classes = self.cfg["classes"]
        self.deer_idx = self.classes.index("DEER")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.half = self.device.type == "cuda"
        log(f"Loading MegaDetector on {self.device.type.upper()}...")
        self.md = load_detector(str(d / "md_v5a.0.1.pt"), force_cpu=self.device.type == "cpu")
        self.nets = {}
        runs = self.cfg["full_runs"] + self.cfg["crop_runs"]
        for i, tag in enumerate(runs, 1):
            log(f"Loading model {i} of {len(runs)} ({tag})...")
            self.nets[tag] = self._load(tag)
        self.iso_x = np.array(self.cfg["iso_x"])
        self.iso_y = np.array(self.cfg["iso_y"])

    def _load(self, tag):
        d = models_dir()
        if tag in SN_RUNS:
            stem = self.cfg["speciesnet"]
            base = torch.load(d / "speciesnet" / f"{stem}.pt", weights_only=False,
                              map_location=self.device).eval()
            M = torch.from_numpy(self._label_matrix(d / "speciesnet" / f"{stem}.labels.txt"))
            if tag == "speciesnet_zs":
                tf = v2.Compose([v2.ToImage(), v2.Resize((480, 480), antialias=False),
                                 v2.ToDtype(torch.float32, scale=True)])
                return dict(kind="zs", net=base, M=M.to(self.device), tf=tf, crop=tight_crop_zs)
            animal = [i for i, c in enumerate(self.classes) if c != "blank"]
            g = Grouped(base, M[:, animal]).to(self.device)
            g.net.load_state_dict(torch.load(d / "sn_s42_320_e8.pt", map_location=self.device, weights_only=True))
            tf = v2.Compose([v2.ToImage(), v2.Resize((320, 320), antialias=True),
                             v2.ToDtype(torch.float32, scale=True)])
            return dict(kind="ft", net=g.eval(), tf=tf, crop=tight_crop_ft, animal=animal)
        import timm
        deer = tag.startswith("deer_")
        mode, _, size = tag.removeprefix("deer_").split("_")[:3]
        net = timm.create_model(MODEL_NAME, pretrained=False, num_classes=2 if deer else len(self.classes),
                                drop_path_rate=0.1)
        net.load_state_dict(torch.load(d / "convnext" / f"{tag}.pt", map_location="cpu", weights_only=True))
        # as FrameDataset in pretrained/train_classifier.py (eval mode)
        tf = v2.Compose([v2.ToImage(), v2.Resize((int(size), int(size)), antialias=True),
                         v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])
        return dict(kind="binary" if deer else "species", mode=mode, net=net.to(self.device).eval(), tf=tf)

    def _label_matrix(self, path):
        """speciesnet_zeroshot.label_matrix: which SpeciesNet labels count for which class."""
        rows = [ln.split(";") for ln in path.read_text().splitlines()]
        M = np.zeros((len(rows), len(self.classes)), dtype=np.float32)
        for i, r in enumerate(rows):
            tax = dict(family=r[3], genus=r[4], species=r[5])
            for c, (level, value) in SN_MAP.items():
                if tax[level] != value:
                    continue
                if c == "COYOTE" and tax["species"] == "familiaris":
                    continue
                if c == "SQUIRRELSANDCHIPMUNKS" and tax["genus"] == "marmota":
                    continue
                M[i, self.classes.index(c)] = 1
        return M

    @property
    def gpu_name(self):
        return torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"

    @staticmethod
    def load(path):
        """(image for the classifiers, image for MegaDetector). The classifiers saw
        the raw pixels in training; MegaDetector's loader applies EXIF rotation."""
        with Image.open(path) as im:
            im = im.convert("RGB") if im.mode != "RGB" else im.copy()
            exif = im.getexif() if hasattr(im, "getexif") else {}
        md_im = ImageOps.exif_transpose(im) if exif.get(0x0112, 1) != 1 else im
        return im, md_im

    @torch.no_grad()
    def p_deer(self, tag, img, box):
        """This run's P(deer) for the photo, mean of plain and mirrored input
        (None for a crop run when there is no box)."""
        m = self.nets[tag]
        if m["kind"] in ("zs", "ft"):
            x = m["tf"](m["crop"](img, box)).permute(1, 2, 0).unsqueeze(0).to(self.device)  # NHWC
            x = torch.cat([x, x.flip(2)])
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.half):
                logits = m["net"](x).float()
            if m["kind"] == "zs":
                q = torch.softmax(logits, 1) @ m["M"]
                q = q / q.sum(1, keepdim=True).clamp_min(1e-12)
                return float(q[:, self.deer_idx].mean())
            pk = torch.softmax(logits, 1)
            return float(pk[:, m["animal"].index(self.deer_idx)].mean())
        if m["mode"] == "crop":
            img = crop_box(img, box)
        x = m["tf"](img).unsqueeze(0).to(self.device)
        x = torch.cat([x, x.flip(-1)])
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.half):
            logits = m["net"](x).float()
        if m["kind"] == "binary":
            return float(torch.softmax(logits, 1)[:, 1].mean())
        if m["mode"] == "crop":
            logits[:, self.classes.index("blank")] = -torch.inf
        return float(torch.softmax(logits, 1)[:, self.deer_idx].mean())

    def detect(self, md_img):
        r = self.md.generate_detections_one_image(md_img, "img", detection_threshold=MD_THRESHOLD)
        animals = [d for d in r.get("detections") or [] if d["category"] == MD_ANIMAL]
        top = max(animals, key=lambda d: d["conf"], default=None)
        return (top["conf"], tuple(top["bbox"])) if top else (0.0, None)

    def predict(self, path) -> Result:
        return self.predict_loaded(*self.load(path))

    def predict_loaded(self, img, md_img) -> Result:
        c = self.cfg
        md_conf, box = self.detect(md_img)
        p_full = float(np.mean([self.p_deer(t, img, None) for t in c["full_runs"]]))
        p_crop = float(np.mean([self.p_deer(t, img, box) for t in c["crop_runs"]])) if box is not None else None
        detected = md_conf >= c["detector_thr"] and p_crop is not None
        w = c["blend_w"]
        p = w * p_crop + (1 - w) * p_full if detected else p_full
        p = float(np.clip(p, EPS, 1 - EPS))
        q = float(np.interp(np.log(p / (1 - p)), self.iso_x, self.iso_y))
        if q >= c["deer_cutoff"] and detected:
            dec = "deer"
        elif q <= c["other_max"]:
            dec = "other"
        else:
            dec = "review"
        return Result(md_conf, box, p_full, p_crop, p, q, dec)


def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXT and p.is_file())
