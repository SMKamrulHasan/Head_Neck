"""
Evaluate a DinoBloom / DINOv2 teacher checkpoint on a labelled image folder.

Same protocol as dinov2/eval/general_patch_eval.py in the DinoBloom repo:
  - extract the CLS-token feature of every image with the frozen backbone
  - 5-fold stratified cross-validation
  - kNN (k=1 and k=20) and logistic regression (linear probe, L2 = 100/(M*C))
  - report accuracy, balanced accuracy and weighted F1 (mean +/- std over folds)

Labels come from the parent folder name (BAS, EBO, EOS, ...).

Put this file in the DinoBloom repo root and run it from there, e.g.:
  python eval_dinobloom.py \
      --checkpoint runs/aml_matek/eval/training_49999/teacher_checkpoint.pth \
      --arch dinov2_vitb14 \
      --data "/home/<you>/research/dataset/PKG - AML-Cytomorphology_LMU"

Add --baseline (and leave out --checkpoint) to score the original DINOv2
weights for comparison.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_ROOT)

EMBED_DIM = {"dinov2_vits14": 384, "dinov2_vitb14": 768, "dinov2_vitl14": 1024, "dinov2_vitg14": 1536}


# ----------------------------------------------------------------------------- data
class FolderDataset(Dataset):
    def __init__(self, root, ext, transform):
        self.paths = sorted(p for p in Path(root).rglob("*" + ext) if p.is_file())
        if not self.paths:
            raise SystemExit(f"No '*{ext}' files found under {root}")
        self.classes = sorted({p.parent.name for p in self.paths})
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        img = Image.open(p).convert("RGB").resize((224, 224))
        return self.transform(img), self.class_to_idx[p.parent.name]


# ----------------------------------------------------------------------------- model
def load_model(arch, checkpoint, baseline):
    # Build the backbone from the repo's own hubconf.py (not facebookresearch/dinov2 main).
    model = torch.hub.load(REPO_ROOT, arch, source="local", pretrained=baseline)
    if baseline:
        return model

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["teacher"] if "teacher" in ckpt else ckpt.get("model", ckpt)

    new_state = {}
    for k, v in state.items():
        if "dino_head" in k or "ibot_head" in k:
            continue
        k = k.replace("_fsdp_wrapped_module.", "").replace("module.", "")
        if k.startswith("backbone."):
            k = k[len("backbone."):]
        new_state[k] = v

    # Training interpolated pos_embed to 16x16 patches (+1 CLS) = 257 tokens.
    model.pos_embed = nn.Parameter(torch.zeros(1, 257, EMBED_DIM[arch]))
    missing, unexpected = model.load_state_dict(new_state, strict=False)
    if missing:
        raise SystemExit(f"Checkpoint is missing {len(missing)} backbone weights, e.g. {missing[:5]}")
    if unexpected:
        print(f"Note: ignored {len(unexpected)} unexpected keys, e.g. {unexpected[:5]}")
    print(f"Loaded {len(new_state)} tensors from {checkpoint}")
    return model


@torch.no_grad()
def extract(model, loader, device):
    model.eval().to(device)
    feats, labels = [], []
    for x, y in tqdm(loader, desc="extracting features"):
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            f = model(x.to(device, non_blocking=True))
        feats.append(f.float().cpu())
        labels.append(y)
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()


# ----------------------------------------------------------------------------- eval
def metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
    }


def evaluate(X, y, classes, out_dir, folds=5, seed=0):
    M, C = X.shape[1], len(classes)
    methods = {
        "knn_1": lambda: KNeighborsClassifier(n_neighbors=1),
        "knn_20": lambda: KNeighborsClassifier(n_neighbors=20),
        "logreg": lambda: LogisticRegression(C=(M * C) / 100, max_iter=1000, solver="lbfgs"),
    }
    per_fold = {m: [] for m in methods}
    oof_pred = {m: np.zeros_like(y) for m in methods}  # out-of-fold predictions

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for i, (tr, te) in enumerate(skf.split(X, y)):
        print(f"\n--- fold {i + 1}/{folds}  (train {len(tr)}, test {len(te)})")
        for name, make in methods.items():
            clf = make().fit(X[tr], y[tr])
            pred = clf.predict(X[te])
            oof_pred[name][te] = pred
            m = metrics(y[te], pred)
            per_fold[name].append(m)
            print(f"{name:7s} " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))

    summary = {}
    print("\n================ summary (mean +/- std over folds) ================")
    for name, runs in per_fold.items():
        summary[name] = {
            k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))}
            for k in runs[0]
        }
        print(f"{name:7s} " + "  ".join(f"{k}={v['mean']:.4f}±{v['std']:.4f}" for k, v in summary[name].items()))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for name in methods:
        labels_present = list(range(C))
        report = classification_report(y, oof_pred[name], labels=labels_present, target_names=classes, digits=4, zero_division=0)
        cm = confusion_matrix(y, oof_pred[name], labels=labels_present)
        (out_dir / f"{name}_report.txt").write_text(report)
        np.savetxt(out_dir / f"{name}_confusion_matrix.csv", cm, fmt="%d", delimiter=",",
                   header=",".join(classes), comments="")
    print(f"\nPer-class reports, confusion matrices and summary.json saved to: {out_dir}")
    print("\nLogistic regression, per class (all folds combined):")
    print((out_dir / "logreg_report.txt").read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", help="teacher_checkpoint.pth from runs/<name>/eval/training_<iter>/")
    ap.add_argument("--arch", default="dinov2_vitb14", choices=list(EMBED_DIM))
    ap.add_argument("--data", required=True, help="folder with one sub-folder per class")
    ap.add_argument("--ext", default=".tiff")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=None, help="output folder (default: next to the checkpoint)")
    ap.add_argument("--baseline", action="store_true", help="evaluate original DINOv2 weights instead")
    args = ap.parse_args()

    if not args.baseline and not args.checkpoint:
        ap.error("give --checkpoint, or --baseline for the original DINOv2 weights")

    if args.out:
        out_dir = Path(args.out)
    elif args.baseline:
        out_dir = Path("runs") / f"baseline_{args.arch}" / "eval_results"
    else:
        out_dir = Path(args.checkpoint).parent / "eval_results"

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    ds = FolderDataset(args.data, args.ext, tf)
    counts = np.bincount([ds.class_to_idx[p.parent.name] for p in ds.paths], minlength=len(ds.classes))
    print(f"{len(ds)} images, {len(ds.classes)} classes: " + ", ".join(f"{c}={n}" for c, n in zip(ds.classes, counts)))
    if counts.min() < args.folds:
        print(f"Warning: smallest class has {counts.min()} images (< {args.folds} folds); "
              "sklearn will warn and that class's scores are unreliable.")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(args.arch, args.checkpoint, args.baseline)
    X, y = extract(model, loader, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "features.npz", features=X, labels=y, classes=np.array(ds.classes),
                        paths=np.array([str(p) for p in ds.paths]))
    print(f"features: {X.shape}")

    evaluate(X, y, ds.classes, out_dir, folds=args.folds)


if __name__ == "__main__":
    main()
