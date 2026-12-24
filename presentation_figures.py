"""
Classification-only figures for a presentation. No segmentation or morphology.

Needs eval_dinobloom.py's two features.npz files and analyze_dinobloom.py next to it.
Uses the same linear classifier and folds as eval_dinobloom.py, so the scores match its output.
Run from the DinoBloom folder:  python presentation_figures.py
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from analyze_dinobloom import (BLUE, CLASS_NAMES, GRID, INK, ORANGE, PALE, SEQ, correct_wrong, embed_2d,
                               load_features, plot_umaps, save)

YOURS, BASE = "Fine-tuned (yours)", "Original DINOv2"


def dataset(paths, y, classes, order, out, rng, n=5):
    fig, ax = plt.subplots(len(order), n, figsize=(1.15 * n + 2, 1.15 * len(order)), squeeze=False)
    for r, j in enumerate(order):
        idx = np.flatnonzero(y == j)
        for a, i in zip(ax[r], rng.choice(idx, min(n, len(idx)), replace=False)):
            a.imshow(Image.open(paths[i]).convert("RGB").resize((160, 160)))
        for a in ax[r]:
            a.set(xticks=[], yticks=[])
            a.spines[:].set_visible(False)
        ax[r, 0].set_ylabel(f"{CLASS_NAMES.get(classes[j], classes[j])}\n{len(idx):,} images", rotation=0,
                            ha="right", va="center", color=INK, labelpad=6)
    save(fig, out, "1_dataset")


def overall(scores, n_types, out):
    names = list(next(iter(scores.values())))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for k, (model, c) in enumerate(((BASE, ORANGE), (YOURS, BLUE))):
        x = np.arange(len(names)) + (k - 0.5) * 0.36
        v = [scores[model][m] for m in names]
        ax.bar(x, v, 0.34, color=c, label=model)
        for a, b in zip(x, v):
            ax.text(a, b + 0.015, f"{b:.1%}", ha="center", fontsize=9)
    ax.set_xticks(range(len(names)), names)
    ax.set(ylim=(0, 1.08), title=f"Classifying {n_types} blood cell types")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="y", c=GRID, lw=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    save(fig, out, "3_overall_scores")


def per_class(rec, y, classes, order, out):
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(order) + 1.4))
    for i, j in enumerate(order):
        ax.plot([rec[BASE][j], rec[YOURS][j]], [i, i], c=PALE, lw=2, zorder=1)
    for m, c in ((BASE, ORANGE), (YOURS, BLUE)):
        ax.scatter(rec[m][order], range(len(order)), s=60, c=c, ec="white", lw=1.5, label=m, zorder=2)
    ax.set_yticks(range(len(order)), [f"{CLASS_NAMES.get(classes[j], classes[j])} (n={np.sum(y == j):,})" for j in order])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="x", c=GRID, lw=0.6)
    ax.set(xlim=(-0.03, 1.03), xlabel="Cells of this type classified correctly",
           title="Accuracy per cell type, most common first")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save(fig, out, "4_accuracy_per_type")


def confusion(y, pred, classes, order, out):
    cm = confusion_matrix(y, pred, labels=order, normalize="true")
    fig, ax = plt.subplots(figsize=(8, 6.6))
    im = ax.imshow(cm, cmap=SEQ, vmin=0, vmax=1)
    for i, j in zip(*np.where(cm >= 0.05)):
        ax.text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center", fontsize=7, color="white" if cm[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(order)), [classes[j] for j in order], rotation=90)
    ax.set_yticks(range(len(order)), [f"{CLASS_NAMES.get(classes[j], classes[j])}  {classes[j]}" for j in order])
    ax.set(xlabel="Predicted type", ylabel="True type", title="Fine-tuned model: where each cell type is classified")
    fig.colorbar(im, shrink=0.7, format=lambda v, _: f"{v:.0%}")
    save(fig, out, "5_confusion_matrix")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="runs/aml_matek/eval/training_49999/eval_results/features.npz")
    ap.add_argument("--baseline_features", default="runs/baseline_dinov2_vitb14/eval_results/features.npz")
    ap.add_argument("--out", default="presentation")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    X, y, classes, paths = load_features(a.features)
    Xb, yb, cb, pb = load_features(a.baseline_features)
    if pb.tolist() != paths.tolist() or cb != classes:
        raise SystemExit("The two features.npz files do not list the same images.")
    order = np.argsort(-np.bincount(y), kind="stable")  # most common type first

    dataset(paths, y, classes, order, out, np.random.default_rng(0))
    print("classifying (this is the slow step)")
    scores, rec, P = {}, {}, {}
    for name, F in ((YOURS, X), (BASE, Xb)):
        clf = LogisticRegression(C=F.shape[1] * len(classes) / 100, max_iter=1000)
        P[name] = cross_val_predict(clf, F, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                                    method="predict_proba", n_jobs=5)
        p = P[name].argmax(1)
        rec[name] = recall_score(y, p, average=None, labels=range(len(classes)), zero_division=0)
        scores[name] = {"Accuracy": accuracy_score(y, p), "Weighted F1": f1_score(y, p, average="weighted"),
                        "Balanced\naccuracy": balanced_accuracy_score(y, p), "Macro F1": f1_score(y, p, average="macro")}
    overall(scores, len(classes), out)
    per_class(rec, y, classes, order, out)
    confusion(y, P[YOURS].argmax(1), classes, order, out)
    correct_wrong(P[YOURS], y, paths, classes, out)
    print("UMAP")
    plot_umaps({YOURS: embed_2d(X), BASE: embed_2d(Xb)}, y, classes, out)
    for old, new in (("01_umap_overview", "2_embeddings"), ("02_umap_by_class", "2b_embeddings_by_type"),
                     ("15_correct_wrong", "6_examples")):
        (out / f"{old}.png").replace(out / f"{new}.png")
    (out / "15_predictions.csv").replace(out / "6_predictions.csv")

    big = [j for j in range(len(classes)) if np.sum(y == j) >= 400]
    text = {m: {k.replace("\n", " "): round(float(v), 4) for k, v in s.items()} for m, s in scores.items()}
    text["accuracy_per_type"] = {classes[j]: {"images": int(np.sum(y == j)), YOURS: round(float(rec[YOURS][j]), 3),
                                              BASE: round(float(rec[BASE][j]), 3)} for j in order}
    text["share_of_images_in_types_with_400_or_more"] = round(float(np.isin(y, big).mean()), 4)
    (out / "scores.json").write_text(json.dumps(text, indent=2))
    print(json.dumps(text, indent=2))
    print("Done:", out.resolve())


if __name__ == "__main__":
    main()
