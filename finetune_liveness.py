"""Fine tune the team's LCC-FASD liveness model (ResNet-18) on webcam frames of the team.

Why: the deployed model scores live faces from the demo webcam at P(real) ~ 0.00 although it
scores LCC-FASD real images at ~1.00 (domain shift). Fine tuning on frames from the same
webcam teaches it what a live face looks like with this camera.

What it does
  1. Reads frames saved by collect_liveness_frames.py (manifest.csv): real -> 1, spoof_* -> 0.
  2. Crops every frame exactly like inference (YuNet, eye alignment, crop_margin from config.yaml).
  3. Starts from backend_core/weights/anti_spoofing/best.pt, trains only layer4 + fc
     (same transfer learning setting as the original training), class weighted cross entropy.
  4. Uses one person (--val-person) only for validation: epoch selection and threshold
     (minimum ACER, ISO/IEC 30107-3). That person is never used for training.
  5. Reports BEFORE vs AFTER on the validation person, and saves everything to
     backend_core/weights/anti_spoofing_webcam/ (the original model is not touched).

Run from the repository root with the virtual environment active:
    python finetune_liveness.py --val-person Khai
Optional: --lcc-dir <folder with real/ and spoof/ PNGs from LCC-FASD> to mix some original
data into training and check that the model still works on it.
Do not commit this file or the data.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
import shutil
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from backend_core.core.config import load_config, resolve_path
from backend_core.core.detector import FaceDetector
from backend_core.core.liveness import LivenessDetector
from backend_core.core.preprocessing import crop_face, preprocess_liveness

REPO = Path(__file__).resolve().parent
LABEL = {"real": 1, "spoof_phone": 0, "spoof_print": 0}


# ----------------------------------------------------------------------------- metrics
def auc_score(y: np.ndarray, s: np.ndarray) -> float:
    """ROC AUC by the rank statistic (positive class = real = 1)."""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metrics_at(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    pred = (s >= thr).astype(int)
    spoof, real = y == 0, y == 1
    apcer = float((pred[spoof] == 1).mean()) if spoof.any() else float("nan")   # spoof accepted as real
    bpcer = float((pred[real] == 0).mean()) if real.any() else float("nan")     # real rejected
    return {"threshold": round(float(thr), 4), "APCER": round(apcer, 4), "BPCER": round(bpcer, 4),
            "ACER": round((apcer + bpcer) / 2, 4), "AUC": round(auc_score(y, s), 4),
            "accuracy": round(float((pred == y).mean()), 4), "mean_P_real_real": round(float(s[real].mean()), 4),
            "mean_P_real_spoof": round(float(s[spoof].mean()), 4), "n_real": int(real.sum()), "n_spoof": int(spoof.sum())}


def best_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Threshold with minimum ACER. When a range of thresholds ties, take the middle of that
    range, so the decision boundary keeps the largest margin to both classes."""
    cands = np.unique(np.concatenate([s, [0.5]]))
    acer = np.array([metrics_at(y, s, t)["ACER"] for t in cands])
    tied = cands[acer == acer.min()]
    return float((tied.min() + tied.max()) / 2)


# ----------------------------------------------------------------------------- data
def load_webcam(data_dir: Path, detector: FaceDetector, margin: float) -> list[dict]:
    rows = list(csv.DictReader(open(data_dir / "manifest.csv", encoding="utf-8")))
    out, skipped = [], 0
    for r in rows:
        img = cv2.imread(str(data_dir / r["path"]))
        face = detector.detect(img, bgr=True) if img is not None else None
        if face is None or r["label"] not in LABEL:
            skipped += 1
            continue
        crop = crop_face(face.aligned_frame, face.box, margin)
        crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)   # stored small; resized again later
        out.append({"img": crop, "y": LABEL[r["label"]], "person": r["person"], "kind": r["label"]})
    print(f"webcam frames: {len(out)} usable, {skipped} skipped (no face or unknown label)")
    return out


def load_lcc(lcc_dir: Path, per_class: int, seed: int) -> list[dict]:
    out = []
    for name, y in (("real", 1), ("spoof", 0)):
        files = sorted((lcc_dir / name).glob("*.png")) + sorted((lcc_dir / name).glob("*.jpg"))
        random.Random(seed).shuffle(files)
        for f in files[:per_class]:
            img = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
            out.append({"img": img, "y": y, "person": "LCC", "kind": f"lcc_{name}"})
    print(f"LCC-FASD images: {Counter(d['kind'] for d in out)}")
    return out


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Mild augmentation that keeps liveness cues: flip, small crop, brightness and contrast."""
    if rng.random() < 0.5:
        img = img[:, ::-1]
    h, w = img.shape[:2]
    k = rng.uniform(0.88, 1.0)
    ch, cw = int(h * k), int(w * k)
    y0, x0 = rng.randint(0, h - ch), rng.randint(0, w - cw)
    img = cv2.resize(np.ascontiguousarray(img[y0:y0 + ch, x0:x0 + cw]), (w, h), interpolation=cv2.INTER_LINEAR)
    a, b = rng.uniform(0.8, 1.2), rng.uniform(-20, 20)
    return np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)


def to_batch(items: list[dict], prep: dict, rng: random.Random | None) -> tuple[torch.Tensor, torch.Tensor]:
    x = np.stack([preprocess_liveness(augment(d["img"], rng) if rng else d["img"], **prep) for d in items])
    return torch.from_numpy(x), torch.tensor([d["y"] for d in items])


@torch.no_grad()
def scores(model: nn.Module, items: list[dict], prep: dict, device, bs: int = 64) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(items), bs):
        x, _ = to_batch(items[i:i + bs], prep, None)
        out.append(torch.softmax(model(x.to(device)), 1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.array([])


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(REPO.parent / "liveness_webcam_data"))
    ap.add_argument("--val-person", help="person used only for validation (default: the person with the fewest frames)")
    ap.add_argument("--lcc-dir", help="optional folder with LCC-FASD real/ and spoof/ images")
    ap.add_argument("--lcc-per-class", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(REPO / "backend_core" / "weights" / "anti_spoofing_webcam"))
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config()
    lc = cfg["liveness"]
    margin = float(lc.get("crop_margin", 0.25))
    print(f"device {device}, crop_margin {margin}")

    base = LivenessDetector.from_config(cfg, device="cpu")          # the deployed model (BEFORE)
    prep = base._prep
    detector = FaceDetector.from_config(cfg)

    data = load_webcam(Path(a.data), detector, margin)
    people = Counter(d["person"] for d in data)
    print("frames per person:", dict(people))
    if len(people) < 2:
        raise SystemExit("need frames of at least 2 people (one is kept for validation)")
    val_person = a.val_person or min(people, key=people.get)
    if val_person not in people:
        raise SystemExit(f"--val-person {val_person} not found; people: {list(people)}")
    train = [d for d in data if d["person"] != val_person]
    val = [d for d in data if d["person"] == val_person]
    for name, part in (("train", train), ("val", val)):
        c = Counter(d["y"] for d in part)
        print(f"{name}: real {c[1]}, spoof {c[0]}")
        if c[0] == 0 or c[1] == 0:
            raise SystemExit(f"{name} set needs both real and spoof frames")
    lcc = load_lcc(Path(a.lcc_dir), a.lcc_per_class, a.seed) if a.lcc_dir else []
    lcc_eval = lcc[len(lcc) // 2:] if lcc else []                    # half for training, half to check forgetting
    train += lcc[:len(lcc) // 2]

    model = copy.deepcopy(base.model).to(device)
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith("layer4") or n.startswith("fc")
    frozen = [m for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d) and not n.startswith("layer4")]

    yv = np.array([d["y"] for d in val])
    s_before = scores(model, val, prep, device)
    before = metrics_at(yv, s_before, base.threshold)
    print(f"\nBEFORE (original threshold {base.threshold:.4f}) on {val_person}: {before}")

    counts = Counter(d["y"] for d in train)
    w = torch.tensor([len(train) / (2 * counts[0]), len(train) / (2 * counts[1])], dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-4)
    rng = random.Random(a.seed)

    history, best = [], None
    for ep in range(1, a.epochs + 1):
        model.train()
        for m in frozen:
            m.eval()                                                  # keep frozen BatchNorm statistics
        rng.shuffle(train)
        t0, total = time.time(), 0.0
        for i in range(0, len(train), a.batch):
            x, y = to_batch(train[i:i + a.batch], prep, rng)
            loss = loss_fn(model(x.to(device)), y.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(y)
        sv = scores(model, val, prep, device)
        thr = best_threshold(yv, sv)
        m = metrics_at(yv, sv, thr)
        row = {"epoch": ep, "train_loss": round(total / len(train), 4), **m, "seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(f"epoch {ep}: loss {row['train_loss']}  val ACER {m['ACER']}  APCER {m['APCER']}  BPCER {m['BPCER']}  "
              f"AUC {m['AUC']}  thr {m['threshold']}")
        if best is None or (m["ACER"], -m["AUC"]) < (best["metrics"]["ACER"], -best["metrics"]["AUC"]):
            best = {"epoch": ep, "metrics": m, "state": copy.deepcopy(model.state_dict())}

    model.load_state_dict(best["state"])
    thr = best["metrics"]["threshold"]
    after = best["metrics"]
    print(f"\nAFTER (epoch {best['epoch']}, threshold {thr:.4f}) on {val_person}: {after}")
    lcc_check = None
    if lcc_eval:
        yl = np.array([d["y"] for d in lcc_eval])
        lcc_check = {"before": metrics_at(yl, scores(base.model.to(device), lcc_eval, prep, device), base.threshold),
                     "after": metrics_at(yl, scores(model, lcc_eval, prep, device), thr)}
        print("LCC-FASD check:", lcc_check)

    # ------------------------------------------------------------------ save (original untouched)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    src = resolve_path(lc["weights"])
    base_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    torch.save({"model_state_dict": {k: v.cpu() for k, v in best["state"].items()}, "epoch": best["epoch"],
                "threshold": thr, "validation_metrics": after, "base_checkpoint_sha256": base_sha,
                "train_config": {"fine_tuning": "layer4_and_fc", "optimizer": "AdamW", "lr": a.lr, "batch_size": a.batch,
                                 "epochs": a.epochs, "seed": a.seed, "crop_margin": margin, "val_person": val_person,
                                 "lcc_mixed_per_class": len(lcc) // 4 if lcc else 0}}, out / "best.pt")
    mc = json.loads(resolve_path(lc["model_config"]).read_text(encoding="utf-8"))
    mc.update({"dataset": "LCC-FASD + team webcam frames (fine tuned)", "best_epoch": best["epoch"],
               "liveness_threshold": thr, "selection_metric": "validation_ACER on held-out team member",
               "base_model": "weights/anti_spoofing/best.pt", "base_checkpoint_sha256": base_sha})
    (out / "model_config.json").write_text(json.dumps(mc, indent=2), encoding="utf-8")
    (out / "threshold.json").write_text(json.dumps({"threshold": thr, "positive_class": "real", "positive_class_index": 1,
                                                    "source": f"validation person {val_person}",
                                                    "selection_method": "minimum_validation_ACER"}, indent=2), encoding="utf-8")
    for name in ("labels.json", "preprocessing_config.json"):
        p = resolve_path(lc["model_config"]).parent / name
        if p.exists():
            shutil.copy(p, out / name)
    results = {"val_person": val_person, "train_frames": dict(Counter(d["kind"] for d in train)),
               "val_frames": dict(Counter(d["kind"] for d in val)), "before": before, "after": after,
               "best_epoch": best["epoch"], "history": history, "lcc_check": lcc_check}
    (out / "finetune_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    rel = out.relative_to(REPO).as_posix() if out.is_relative_to(REPO) else out.as_posix()
    print(f"\nSaved to {out}\nTo use it, set in backend_core/configs/config.yaml under liveness:")
    print(f"  weights: {rel}/best.pt\n  model_config: {rel}/model_config.json\n"
          f"  threshold_file: {rel}/threshold.json\n  labels: {rel}/labels.json\n  threshold_override: null")


if __name__ == "__main__":
    main()
