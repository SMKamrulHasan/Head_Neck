"""
Single-cell morphology analysis of a trained DinoBloom model, modelled on
"Unbiased single-cell morphology with self-supervised vision transformers"
(Doron et al. 2023), adapted to stained blood-cell images.

Run eval_dinobloom.py first: this script reuses the features.npz it saves.
Put this file in the DinoBloom repo root, next to eval_dinobloom.py.

  python analyze_dinobloom.py \
      --features runs/aml_matek/eval/training_49999/eval_results/features.npz \
      --baseline_features runs/baseline_dinov2_vitb14/eval_results/features.npz \
      --checkpoint runs/aml_matek/eval/training_49999/teacher_checkpoint.pth

--baseline_features is optional (adds original DINOv2 to the comparisons).
--checkpoint is optional (needed only for attention maps and patch tokens).

Output                                   Counterpart in the paper
01_umap_overview, 02_umap_by_class       Fig 2A/B  UMAP, learned vs hand-made features
03_factors_of_variation                  Fig 2C    mutual information per feature
04_classification, 05_confusion_*        Fig 3A/B  macro F1 and confusion matrices
06_class_similarity                      Fig 4C/E  cosine similarity between groups
07_maturation                            Fig 4D    diffusion pseudotime
08_heterogeneity, 09_typical_atypical    Fig 5     single-cell heterogeneity
10_attention, 11_attention_iou,
12_patch_pca                             Fig 6     subcellular features
13_morphology_stats, 14_morphology_decoding, 15_correct_wrong, 00_segmentation_check
                                         not in the paper
"""

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy import ndimage as ndi
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import cdist, squareform
from scipy.stats import kruskal, spearmanr
from skimage import color, filters, measure, morphology, segmentation
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import adjusted_mutual_info_score, confusion_matrix, f1_score, r2_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
CLASS_NAMES = {
    "BAS": "Basophil", "EBO": "Erythroblast", "EOS": "Eosinophil", "KSC": "Smudge cell",
    "LYA": "Lymphocyte (atypical)", "LYT": "Lymphocyte (typical)", "MMZ": "Metamyelocyte",
    "MOB": "Monoblast", "MON": "Monocyte", "MYB": "Myelocyte", "MYO": "Myeloblast",
    "NGB": "Neutrophil (band)", "NGS": "Neutrophil (segmented)", "PMB": "Promyelocyte (bilobed)",
    "PMO": "Promyelocyte",
}
GROUPS = {
    "Immature": ["MYO", "MOB", "PMO", "PMB", "MYB", "MMZ", "EBO"],
    "Mature": ["NGB", "NGS", "EOS", "BAS", "MON", "LYT"],
}
# Textbook order of neutrophil maturation. Used only to CHECK the pseudotime, never to compute it.
MATURATION = ["MYO", "PMO", "MYB", "MMZ", "NGB", "NGS"]

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, PALE = "#191919", "#666666", "#e6e6e6", "#d4d4d4"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#257de0", "#f2f2f2", "#f47230"])
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.titlecolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "axes.titlesize": 10, "legend.frameon": False, "figure.dpi": 110,
})


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  saved", name + ".png")


# ------------------------------------------------------------------ segmentation and morphology
def segment(rgb):
    """Approximate nucleus and cytoplasm masks from stain colour. No manual masks are used."""
    small = filters.gaussian(rgb, 1.5, channel_axis=-1)  # float, 0..1
    green = small[..., 1]
    h, w = green.shape
    # Nuclei absorb green light most, red cells and cytoplasm less, background least.
    t_nuc, t_bg = filters.threshold_multiotsu(green, classes=3)
    area = h * w
    nuc = morphology.binary_opening(green < t_nuc, morphology.disk(3))
    nuc = morphology.remove_small_objects(ndi.binary_fill_holes(nuc), int(area * 0.002))
    lab = measure.label(nuc)
    if lab.max() == 0:
        return None
    yy, xx = np.mgrid[:h, :w]
    centre_dist = np.hypot(yy - h / 2, xx - w / 2)
    regions = measure.regionprops(lab)
    # Main nucleus: large and close to the centre, where the dataset places the cell.
    main = max(regions, key=lambda r: r.area * np.exp(-centre_dist[lab == r.label].min() / (0.12 * w)))
    # Add nearby pieces, because segmented neutrophils have separate-looking lobes.
    near = ndi.distance_transform_edt(lab != main.label) < 0.05 * w
    keep = [r.label for r in regions if r.label == main.label or (near & (lab == r.label)).any()]
    nucleus = np.isin(lab, keep)

    # Whole cell: split touching objects with a watershed, seeded by the nucleus and by its neighbours.
    fg = ndi.binary_fill_holes(morphology.binary_opening(green < t_bg, morphology.disk(2))) | nucleus
    dist_nuc = ndi.distance_transform_edt(~nucleus)
    dist = ndi.distance_transform_edt(fg)
    far = fg & (dist_nuc > 0.09 * w)
    seeds = morphology.h_maxima(np.where(far, dist, 0), 2).astype(bool) & far & (dist > 0.03 * w)
    markers = measure.label(seeds)
    markers[markers > 0] += 1
    markers[nucleus] = 1
    cell = segmentation.watershed(-dist + 0.5 * dist_nuc, markers, mask=fg) == 1
    cell &= dist_nuc < 0.16 * w
    cell = morphology.binary_opening(cell, morphology.disk(3)) | nucleus
    lc = measure.label(cell)
    cell = np.isin(lc, np.unique(lc[nucleus]))
    return nucleus, cell, ~fg


def morphology_features(path):
    try:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        seg = segment(rgb)
        if seg is None:
            return None
        nuc, cell, bg = seg
        cyto = cell & ~nuc
        p = measure.regionprops(nuc.astype(np.uint8))[0]
        lab = color.rgb2lab(rgb)
        gray = color.rgb2gray(rgb)
        border = nuc[0].any() or nuc[-1].any() or nuc[:, 0].any() or nuc[:, -1].any()
        na, ca = float(nuc.sum()), float(cell.sum())
        perim = measure.perimeter(nuc)
        f = {
            "nucleus_area": na,
            "cell_area": ca,
            "nucleus_to_cell_ratio": na / ca,
            "nucleus_roundness": min(4 * np.pi * na / max(perim, 1) ** 2, 1.0),
            "nucleus_solidity": p.solidity,
            "nucleus_elongation": p.eccentricity,
            "nucleus_lightness": lab[nuc][:, 0].mean(),
            "nucleus_redness": lab[nuc][:, 1].mean(),
            "nucleus_blueness": -lab[nuc][:, 2].mean(),
            "nucleus_texture": gray[nuc].std(),
        }
        enough = cyto.sum() > 0.03 * na
        for name, val in (("lightness", 0), ("redness", 1), ("blueness", 2)):
            v = lab[cyto][:, val].mean() if enough else np.nan
            f["cytoplasm_" + name] = -v if name == "blueness" else v
        f["cytoplasm_texture"] = gray[cyto].std() if enough else np.nan
        f["_background_lightness"] = lab[bg][:, 0].mean() if bg.sum() > 50 else np.nan
        f["_nucleus_touches_border"] = bool(border)
        return f
    except Exception as e:
        print("  could not measure", path, e)
        return None


def segmentation_check(paths, y, classes, out, rng, n=3):
    fig, ax = plt.subplots(n, len(classes), figsize=(1.3 * len(classes), 1.45 * n), squeeze=False)
    for j, c in enumerate(classes):
        idx = np.flatnonzero(y == j)
        idx = rng.choice(idx, min(n, len(idx)), replace=False)
        for i in range(n):
            ax[i, j].axis("off")
            if i >= len(idx):
                continue
            rgb = np.asarray(Image.open(paths[idx[i]]).convert("RGB"))
            ax[i, j].imshow(rgb)
            seg = segment(rgb)
            if seg is not None:
                ax[i, j].contour(seg[0], [0.5], colors="#f2e600", linewidths=1)
                ax[i, j].contour(seg[1], [0.5], colors="#00e5ff", linewidths=1)
        ax[0, j].set_title(c)
    fig.suptitle("Check these by eye: automatic nucleus (yellow) and cell (cyan) outlines", y=1.02)
    save(fig, out, "00_segmentation_check")


# ------------------------------------------------------------------ UMAP
def embed_2d(X):
    Z = StandardScaler().fit_transform(X)
    if Z.shape[1] > 100:
        Z = PCA(100, random_state=SEED).fit_transform(Z)
    import umap

    return umap.UMAP(spread=4, random_state=SEED).fit_transform(Z)


def plot_umaps(emb, y, classes, out):
    fig, axes = plt.subplots(1, len(emb), figsize=(5.6 * len(emb), 5.2), squeeze=False)
    group = np.array([next((g for g, m in GROUPS.items() if c in m), "Other") for c in classes])[y]
    for ax, (name, E) in zip(axes[0], emb.items()):
        for g, col in (("Other", AQUA), ("Mature", BLUE), ("Immature", ORANGE)):
            m = group == g
            if m.any():
                ax.scatter(*E[m].T, s=3, c=col, alpha=0.5, lw=0, label=g, rasterized=True)
        for j, c in enumerate(classes):
            ax.text(*np.median(E[y == j], axis=0), c, fontsize=8, weight="bold", ha="center",
                    bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.8))
        ax.set(title=name, xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2")
    axes[0, 0].legend(markerscale=4, loc="best")
    save(fig, out, "01_umap_overview")

    name, E = next(iter(emb.items()))
    cols = 5
    rows = int(np.ceil(len(classes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.5 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for j, (ax, c) in enumerate(zip(axes.flat, classes)):
        ax.scatter(*E.T, s=1, c=PALE, lw=0, rasterized=True)
        m = y == j
        ax.scatter(*E[m].T, s=12 if m.sum() < 200 else 3, c=BLUE, lw=0, rasterized=True)
        ax.set_title(f"{CLASS_NAMES.get(c, c)}\n{c}, n={m.sum():,}", fontsize=8)
    fig.suptitle(f"Where each cell type sits in the UMAP ({name})", y=1.01)
    save(fig, out, "02_umap_by_class")


# ------------------------------------------------------------------ factors of variation
def factors_of_variation(sets, y, morph, out, rng):
    def bins(v, k=10):
        return pd.qcut(pd.Series(v).rank(method="first"), k, labels=False).to_numpy()

    ok = np.flatnonzero(morph[["nucleus_area", "_background_lightness"]].notna().all(axis=1))
    s = rng.choice(ok, min(4000, len(ok)), replace=False)
    factors = {
        "Cell type": y[s],
        "Nucleus size": bins(morph["nucleus_area"].to_numpy()[s]),
        "Background brightness\n(technical)": bins(morph["_background_lightness"].to_numpy()[s]),
    }
    rows = []
    for name, X in sets.items():
        ami = np.array([[adjusted_mutual_info_score(f, bins(X[s, d])) for f in factors.values()]
                        for d in range(X.shape[1])])
        best = ami.argmax(1)
        best[ami.max(1) < 0.01] = -1
        rows.append([np.mean(best == k) * 100 for k in range(3)] + [np.mean(best == -1) * 100])
    df = pd.DataFrame(rows, index=list(sets), columns=[k.replace("\n", " ") for k in factors] + ["None"])
    df.to_csv(out / "03_factors_of_variation.csv")
    fig, ax = plt.subplots(figsize=(7, 0.7 * len(df) + 1.2))
    left = np.zeros(len(df))
    for col, c in zip(df.columns, (BLUE, ORANGE, AQUA, PALE)):
        ax.barh(df.index, df[col], left=left, color=c, edgecolor="white", lw=2, height=0.55, label=col)
        for i, v in enumerate(df[col]):
            if v >= 8:
                ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=8, color=INK)
        left += df[col].to_numpy()
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="% of features", title="What each feature is most informative about")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35 if len(df) > 1 else -0.6), ncol=4, fontsize=8)
    save(fig, out, "03_factors_of_variation")


# ------------------------------------------------------------------ classification
def classify(sets, y, classes, out, folds):
    # NOTE: folds are random over images. See the patient-leakage warning printed at the end.
    skf = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    f1s, proba_first = {}, None
    for name, X in sets.items():
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01 if X.shape[1] > 100 else 1.0,
                                                                class_weight="balanced", max_iter=500))
        P = cross_val_predict(clf, X, y, cv=skf, method="predict_proba", n_jobs=min(folds, 5))
        pred = P.argmax(1)
        if proba_first is None:
            proba_first = P
        f1s[name] = f1_score(y, pred, average=None, labels=range(len(classes)), zero_division=0)
        cm = confusion_matrix(y, pred, labels=range(len(classes)), normalize="true")
        fig, ax = plt.subplots(figsize=(7, 6.2))
        im = ax.imshow(cm, cmap=SEQ, vmin=0, vmax=1)
        for i, j in zip(*np.where(cm >= 0.05)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(classes)), classes, rotation=90)
        ax.set_yticks(range(len(classes)), [f"{c} (n={np.sum(y == k):,})" for k, c in enumerate(classes)])
        ax.set(xlabel="Predicted", ylabel="True", title=f"{name}: fraction of each true class")
        fig.colorbar(im, shrink=0.7)
        save(fig, out, "05_confusion_" + name.split(" ")[0].lower())
    df = pd.DataFrame(f1s, index=classes)
    df.loc["MACRO MEAN"] = df.mean()
    df.to_csv(out / "04_classification_f1.csv")
    order = df.index[:-1][np.argsort(df.iloc[:-1, 0].to_numpy())].tolist()
    show = df.loc[["MACRO MEAN"] + order]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(show) + 1.4))
    for i, (_, r) in enumerate(show.iterrows()):
        ax.plot([r.min(), r.max()], [i, i], c=GRID, lw=2, zorder=1)
    for name, c in zip(df.columns, (BLUE, ORANGE, AQUA)):
        ax.scatter(show[name], range(len(show)), s=55, c=c, ec="white", lw=1.5, label=name, zorder=2)
    n = {c: np.sum(y == k) for k, c in enumerate(classes)}
    ax.set_yticks(range(len(show)), [f"{c} (n={n[c]:,})" if c in n else "Macro mean" for c in show.index])
    ax.axhline(0.5, c=PALE, lw=1)
    ax.grid(axis="x", c=GRID, lw=0.6)
    ax.set(xlim=(-0.02, 1.02), xlabel="F1 score (cross-validated)", title="Cell type classification")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    save(fig, out, "04_classification")
    return proba_first, df.loc["MACRO MEAN"].to_dict()


def correct_wrong(P, y, paths, classes, out):
    pred, conf = P.argmax(1), P.max(1)
    pd.DataFrame({"path": paths, "true": np.array(classes)[y], "predicted": np.array(classes)[pred],
                  "confidence": conf}).to_csv(out / "15_predictions.csv", index=False)
    fig, ax = plt.subplots(len(classes), 8, figsize=(11, 1.5 * len(classes)), squeeze=False)
    for a in ax.flat:
        a.axis("off")
    for j, c in enumerate(classes):
        for off, m in ((0, pred == y), (4, pred != y)):
            idx = np.flatnonzero((y == j) & m)
            for k, i in enumerate(idx[np.argsort(-conf[idx])][:4]):
                a = ax[j, off + k]
                a.imshow(Image.open(paths[i]).convert("RGB").resize((160, 160)))
                a.set_title(f"{c} → {classes[pred[i]]}  {conf[i]:.2f}", fontsize=7)
    fig.text(0.31, 0.9, "Most confident CORRECT", ha="center", weight="bold")
    fig.text(0.72, 0.9, "Most confident WRONG  (true → predicted)", ha="center", weight="bold")
    save(fig, out, "15_correct_wrong")


# ------------------------------------------------------------------ similarity between classes
def class_similarity(X, y, classes, out):
    Z = PCA(min(50, X.shape[1]), random_state=SEED).fit_transform(StandardScaler().fit_transform(X))
    M = np.stack([Z[y == j].mean(0) for j in range(len(classes))])
    M -= M.mean(0)  # centre on the average class so that rare and common classes count equally
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    S = M @ M.T
    D = np.clip(1 - S, 0, None)
    np.fill_diagonal(D, 0)
    o = leaves_list(linkage(squareform(D, checks=False), "average", optimal_ordering=True))
    names = [classes[i] for i in o]
    pd.DataFrame(S[np.ix_(o, o)], names, names).to_csv(out / "06_class_similarity.csv")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(S[np.ix_(o, o)], cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(o)), names, rotation=90)
    ax.set_yticks(range(len(o)), [f"{CLASS_NAMES.get(c, c)}  {c}" for c in names])
    ax.set_title("Similarity between cell types in model feature space")
    fig.colorbar(im, shrink=0.7, label="cosine similarity")
    save(fig, out, "06_class_similarity")


# ------------------------------------------------------------------ maturation
def maturation(X, y, classes, out, rng, cap=200):
    stages = [c for c in MATURATION if c in classes]
    if len(stages) < 3:
        return print("  skipped maturation: needs at least 3 of", MATURATION)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == classes.index(c)),
                                     min(cap, np.sum(y == classes.index(c))), replace=False) for c in stages])
    stage = np.array([stages.index(classes[k]) for k in y[idx]])
    Z = StandardScaler().fit_transform(X[idx])
    Z = PCA(min(50, *Z.shape), random_state=SEED).fit_transform(Z)
    # Diffusion map with a locally scaled Gaussian kernel (Haghverdi et al. 2016).
    d = cdist(Z, Z)
    sig = np.sort(d, 1)[:, min(15, len(d) - 1)]
    W = np.exp(-(d**2) / (2 * np.outer(sig, sig)))
    q = W.sum(1)
    W /= np.outer(q, q)
    q = np.sqrt(W.sum(1))
    lam, V = np.linalg.eigh(W / np.outer(q, q))
    lam, V = lam[::-1][1:16], V[:, ::-1][:, 1:16] / q[:, None]
    lam = np.clip(lam, 0, 0.9999)
    DC = V * (lam / (1 - lam))
    first = np.flatnonzero(stage == 0)
    root = first[np.linalg.norm(Z[first] - np.median(Z[first], 0), axis=1).argmin()]
    pt = np.linalg.norm(DC - DC[root], axis=1)
    pt /= pt.max()
    rho = spearmanr(pt, stage)[0]
    # Every stage counts equally, whatever its size.
    med = [np.median(pt[stage == k]) for k in range(len(stages))]
    pd.DataFrame({"index": idx, "stage": [stages[s] for s in stage], "pseudotime": pt}).to_csv(
        out / "07_maturation.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    ramp = LinearSegmentedColormap.from_list("o", ["#84b9f3", "#0e3d7e"])(np.linspace(0, 1, len(stages)))
    for k, c in enumerate(stages):
        m = stage == k
        ax[0].scatter(V[m, 0], V[m, 1], s=14, color=ramp[k], ec="white", lw=0.3, label=c)
        ax[1].scatter(pt[m], k + rng.uniform(-0.22, 0.22, m.sum()), s=8, color=ramp[k], alpha=0.6, lw=0)
        ax[1].plot([med[k]] * 2, [k - 0.35, k + 0.35], c=ORANGE, lw=2.5)
    ax[0].legend(title="Stage", markerscale=1.5)
    ax[0].set(title="Diffusion map of neutrophil lineage", xlabel="Diffusion component 1",
              ylabel="Diffusion component 2", xticks=[], yticks=[])
    ax[1].set_yticks(range(len(stages)), [f"{CLASS_NAMES[c]} (n={np.sum(stage == k)})" for k, c in enumerate(stages)])
    ax[1].invert_yaxis()
    ax[1].set(xlabel=f"Pseudotime from a typical {stages[0]} cell (orange = median)",
              title=f"Agreement with known order: Spearman {rho:.2f}")
    fig.tight_layout()
    save(fig, out, "07_maturation")
    return float(rho)


# ------------------------------------------------------------------ heterogeneity
def heterogeneity(X, y, paths, classes, out, rng):
    Z = PCA(min(50, X.shape[1]), random_state=SEED).fit_transform(StandardScaler().fit_transform(X))
    rows, dist = [], np.zeros(len(y))
    for j, c in enumerate(classes):
        idx = np.flatnonzero(y == j)
        dist[idx] = np.linalg.norm(Z[idx] - np.median(Z[idx], 0), axis=1)
        # Mean pairwise distance does not depend on class size; the bootstrap gives its uncertainty.
        s = rng.choice(idx, min(300, len(idx)), replace=False)
        D = cdist(Z[s], Z[s])
        boot = []
        for _ in range(200):
            b = rng.integers(0, len(s), len(s))
            off = b[:, None] != b[None]
            boot.append(D[np.ix_(b, b)][off].mean())
        full = D[~np.eye(len(s), dtype=bool)].mean()
        rows.append((c, len(idx), full, *np.percentile(boot, [2.5, 97.5])))
    df = pd.DataFrame(rows, columns=["class", "n", "mean_pairwise_distance", "ci_low", "ci_high"]).sort_values(
        "mean_pairwise_distance")
    df.to_csv(out / "08_heterogeneity.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(df) + 1.2))
    ax.hlines(range(len(df)), df.ci_low, df.ci_high, color=PALE, lw=4)
    ax.scatter(df.mean_pairwise_distance, range(len(df)), s=45, c=BLUE, ec="white", zorder=3)
    ax.set_yticks(range(len(df)), [f"{CLASS_NAMES.get(c, c)} (n={n:,})" for c, n in zip(df["class"], df.n)])
    ax.grid(axis="x", c=GRID, lw=0.6)
    ax.set(xlabel="Mean distance between two cells of the same type (grey = 95% bootstrap interval)",
           title="How varied each cell type looks to the model")
    save(fig, out, "08_heterogeneity")

    fig, ax = plt.subplots(len(classes), 10, figsize=(12, 1.3 * len(classes)), squeeze=False)
    for a in ax.flat:
        a.set(xticks=[], yticks=[])
        a.spines[:].set_visible(False)
    for j, c in enumerate(classes):
        idx = np.flatnonzero(y == j)
        idx = idx[np.argsort(dist[idx])]
        half = min(5, len(idx) // 2)
        for col, i in list(enumerate(idx[:half])) + [(9 - k, i) for k, i in enumerate(idx[::-1][:half])]:
            ax[j, col].imshow(Image.open(paths[i]).convert("RGB").resize((160, 160)))
        ax[j, 0].set_ylabel(c, rotation=0, ha="right", va="center", color=INK)
    ax[0, 2].set_title("Most typical", weight="bold")
    ax[0, 7].set_title("Most unusual", weight="bold")
    save(fig, out, "09_typical_atypical")


# ------------------------------------------------------------------ morphology statistics
def morphology_stats(morph, names, y, classes, out):
    rows = []
    for f in names:
        v = morph[f].to_numpy(float)
        g = [v[(y == j) & np.isfinite(v)] for j in range(len(classes))]
        g = [a for a in g if len(a) >= 5]
        n, k = sum(map(len, g)), len(g)
        if k < 2 or np.ptp(np.concatenate(g)) == 0:
            continue
        H, p = kruskal(*g)
        rows.append((f, n, H, p, max(0.0, (H - k + 1) / (n - k))))
    df = pd.DataFrame(rows, columns=["feature", "n", "H", "p", "eta_squared"])
    # Benjamini-Hochberg correction
    o = np.argsort(df.p.to_numpy())
    adj = np.minimum.accumulate((df.p.to_numpy()[o] * len(df) / np.arange(1, len(df) + 1))[::-1])[::-1]
    df.loc[o, "p_adjusted"] = np.minimum(adj, 1)
    df = df.sort_values("eta_squared", ascending=False)
    df.to_csv(out / "13_morphology_stats.csv", index=False)
    morph[names].groupby(np.array(classes)[y]).describe().to_csv(out / "13_morphology_summary.csv")

    feats = df.feature.tolist()
    V = morph[feats]
    spread = (V.quantile(0.75) - V.quantile(0.25)) / 1.349
    Z = (V - V.median()) / spread.where(spread > 0, V.std())
    M = Z.groupby(y).median().reindex(range(len(classes))).to_numpy().T
    fig, ax = plt.subplots(1, 2, figsize=(12, 0.34 * len(feats) + 1.6), width_ratios=[3, 1], sharey=True)
    im = ax[0].imshow(M, cmap=DIV, vmin=-2.5, vmax=2.5, aspect="auto")
    ax[0].set_xticks(range(len(classes)), classes, rotation=90)
    ax[0].set_yticks(range(len(feats)), [f.replace("_", " ") for f in feats])
    ax[0].set_title("Class median vs all cells (robust z-score)")
    fig.colorbar(im, ax=ax[0], shrink=0.8, extend="both")
    ax[1].barh(range(len(feats)), df.eta_squared, color=BLUE, height=0.55)
    ax[1].tick_params(labelleft=False)
    ax[1].grid(axis="x", c=GRID, lw=0.6)
    ax[1].set(title="Effect size of cell type", xlabel="η² (Kruskal-Wallis)", xlim=(0, 1))
    save(fig, out, "13_morphology_stats")


def morphology_decoding(sets, morph, names, out, rng, folds):
    s = rng.choice(len(morph), min(6000, len(morph)), replace=False)
    res = {}
    for name, X in sets.items():
        res[name] = []
        for f in names:
            v = morph[f].to_numpy(float)[s]
            ok = np.isfinite(v)
            if ok.sum() < 50 or np.ptp(v[ok]) == 0:
                res[name].append(np.nan)
                continue
            m = make_pipeline(StandardScaler(), RidgeCV(np.logspace(1, 5, 5)))
            cv = StratifiedKFold(folds, shuffle=True, random_state=SEED).split(
                X[s][ok], pd.qcut(pd.Series(v[ok]).rank(method="first"), 5, labels=False))
            res[name].append(r2_score(v[ok], cross_val_predict(m, X[s][ok], v[ok], cv=list(cv), n_jobs=min(folds, 5))))
    df = pd.DataFrame(res, index=names).sort_values(next(iter(res)))
    df.to_csv(out / "14_morphology_decoding.csv")
    fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(df) + 1.4))
    for name, c in zip(df.columns, (BLUE, ORANGE)):
        ax.scatter(df[name].clip(lower=0), range(len(df)), s=55, c=c, ec="white", lw=1.5, label=name)
    ax.set_yticks(range(len(df)), [f.replace("_", " ") for f in df.index])
    ax.grid(axis="x", c=GRID, lw=0.6)
    ax.set(xlim=(-0.02, 1.02), xlabel="R² on held-out cells (0 = not encoded, 1 = perfectly encoded)",
           title="Morphology that can be read from the model's features")
    if len(df.columns) > 1:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    save(fig, out, "14_morphology_decoding")


# ------------------------------------------------------------------ attention and patch tokens
def tokens_and_attention(model, images, device):
    """Patch tokens [B, 256, D] and last-layer CLS attention [B, heads, 256]."""
    import torch

    attn_layer = model.blocks[-1].attn
    grabbed = {}
    # xformers never returns attention weights, so recompute them from the query/key projection.
    hook = attn_layer.qkv.register_forward_hook(lambda m, i, o: grabbed.update(qkv=o.detach().float()))
    toks, atts = [], []
    try:
        for i in range(0, len(images), 16):
            x = torch.stack(images[i:i + 16]).to(device)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                t = model.forward_features(x)["x_norm_patchtokens"].float().cpu().numpy()
            B, N, C3 = grabbed["qkv"].shape
            h = attn_layer.num_heads
            q, k, _ = grabbed["qkv"].reshape(B, N, 3, h, C3 // 3 // h).permute(2, 0, 3, 1, 4)
            a = (q[:, :, :1] @ k.transpose(-2, -1) * (C3 // 3 // h) ** -0.5).softmax(-1)
            toks.append(t)
            atts.append(a[:, :, 0, 1:].cpu().numpy())
    finally:
        hook.remove()
    return np.concatenate(toks), np.concatenate(atts)


def subcellular(args, paths, y, classes, out, rng, per_class=8):
    import torch
    from torchvision import transforms

    from eval_dinobloom import load_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.arch, args.checkpoint, False).to(device).eval()
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    idx = np.concatenate([rng.choice(np.flatnonzero(y == j), min(per_class, np.sum(y == j)), replace=False)
                          for j in range(len(classes))])
    pil = [Image.open(paths[i]).convert("RGB").resize((224, 224)) for i in idx]
    T, A = tokens_and_attention(model, [tf(p) for p in pil], device)
    n, heads, P = A.shape
    g = int(np.sqrt(P))
    up = lambda m: np.asarray(Image.fromarray(m.astype(np.float32)).resize((224, 224), Image.BICUBIC))
    show = [int(np.flatnonzero(y[idx] == j)[0]) for j in range(len(classes))]

    # Overlap of each head with nucleus, cytoplasm and surroundings
    regions = ["Nucleus", "Cytoplasm", "Outside cell"]
    iou = np.full((n, heads, 3), np.nan)
    for i, k in enumerate(idx):
        seg = segment(np.asarray(Image.open(paths[k]).convert("RGB")))
        if seg is None:
            continue
        frac = [np.asarray(Image.fromarray(m.astype(np.float32)).resize((g, g), Image.BOX))
                for m in (seg[0], seg[1] & ~seg[0], ~seg[1])]
        lab = np.argmax(frac, 0).ravel()
        for h in range(heads):
            a = A[i, h]
            on = a > filters.threshold_otsu(a)
            for r in range(3):
                m = lab == r
                iou[i, h, r] = (on & m).sum() / max((on | m).sum(), 1)
    # A large region overlaps more by chance, so average over cells and print the values.
    M = np.nanmean(iou, 0)
    pd.DataFrame(M, [f"head {h + 1}" for h in range(heads)], regions).to_csv(out / "11_attention_iou.csv")
    fig, ax = plt.subplots(figsize=(4.6, 0.36 * heads + 1.2))
    im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=max(0.5, M.max()), aspect="auto")
    for h, r in np.ndindex(M.shape):
        ax.text(r, h, f"{M[h, r]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if M[h, r] > 0.55 * max(0.5, M.max()) else INK)
    ax.set_xticks(range(3), regions)
    ax.set_yticks(range(heads), [f"Head {h + 1}" for h in range(heads)])
    ax.set_title(f"Overlap (IoU) of attention with cell parts\nmean of {n} cells")
    fig.colorbar(im, shrink=0.7)
    save(fig, out, "11_attention_iou")

    best = [int(M[:, r].argmax()) for r in range(3)]
    cols = ["Image", "Mean of heads"] + [f"Head {b + 1}\n(best: {r.lower()})" for b, r in zip(best, regions)]
    fig, ax = plt.subplots(len(show), 5, figsize=(8, 1.6 * len(show)), squeeze=False)
    for r, i in enumerate(show):
        maps = [A[i].mean(0)] + [A[i, b] for b in best]
        for c in range(5):
            ax[r, c].imshow(pil[i])
            ax[r, c].set(xticks=[], yticks=[])
            if c:
                ax[r, c].imshow(up(maps[c - 1].reshape(g, g)), cmap="inferno", alpha=0.6)
            if r == 0:
                ax[r, c].set_title(cols[c], fontsize=8)
        ax[r, 0].set_ylabel(classes[y[idx[i]]], rotation=0, ha="right", va="center", color=INK)
    save(fig, out, "10_attention")

    # PCA of patch tokens, shared by all cells: equal colours mean similar local appearance
    F = T.reshape(-1, T.shape[-1])
    pcs = PCA(4, random_state=SEED).fit_transform(F).reshape(n, g, g, 4)
    lo, hi = np.percentile(pcs, [2, 98], axis=(0, 1, 2))
    pcs = np.clip((pcs - lo) / (hi - lo), 0, 1)
    fig, ax = plt.subplots(3, len(show), figsize=(1.35 * len(show), 4.4), squeeze=False)
    for c, i in enumerate(show):
        ax[0, c].imshow(pil[i])
        ax[1, c].imshow(pcs[i, ..., 0], cmap="gray", vmin=0, vmax=1)
        ax[2, c].imshow(pcs[i, ..., 1:])
        ax[0, c].set_title(classes[y[idx[i]]])
    for r, t in enumerate(("Image", "PC 1", "PC 2-4\nas RGB")):
        ax[r, 0].set_ylabel(t, rotation=0, ha="right", va="center", color=INK)
    for a in ax.flat:
        a.set(xticks=[], yticks=[])
    fig.suptitle("Principal components of the patch tokens", y=0.98)
    save(fig, out, "12_patch_pca")


# ------------------------------------------------------------------ main
def load_features(path):
    d = np.load(path, allow_pickle=False)
    return d["features"].astype(np.float32), d["labels"].astype(int), [str(c) for c in d["classes"]], d["paths"].astype(str)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, help="features.npz saved by eval_dinobloom.py")
    ap.add_argument("--baseline_features", help="features.npz from eval_dinobloom.py --baseline")
    ap.add_argument("--checkpoint", help="teacher_checkpoint.pth, for attention maps and patch tokens")
    ap.add_argument("--arch", default="dinov2_vitb14")
    ap.add_argument("--out", help="output folder (default: 'analysis' next to features.npz)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    out = Path(args.out) if args.out else Path(args.features).parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    X, y, classes, paths = load_features(args.features)
    rng = np.random.default_rng(SEED)
    print(f"{len(y):,} cells, {len(classes)} classes, {X.shape[1]} features. Output: {out}")

    print("[1/9] segmentation and morphology")
    segmentation_check(paths, y, classes, out, rng)
    cache = out / "morphology.csv"
    morph = pd.read_csv(cache) if cache.exists() else None
    if morph is None or morph["path"].tolist() != paths.tolist():
        with ProcessPoolExecutor(args.workers) as ex:
            rows = list(ex.map(morphology_features, paths, chunksize=16))
        morph = pd.DataFrame([r or {} for r in rows])
        morph.insert(0, "path", paths)
        morph.insert(1, "class", np.array(classes)[y])
        morph.to_csv(cache, index=False)
    names = [c for c in morph.columns if c not in ("path", "class") and not c.startswith("_")]
    print(f"  no nucleus found in {morph['nucleus_area'].isna().sum()} images; "
          f"nucleus touches the image edge in {(morph['_nucleus_touches_border'] == True).sum()}")

    # Same cells in the same order for every feature set
    sets = {"DinoBloom (yours)": X}
    if args.baseline_features:
        Xb, yb, cb, pb = load_features(args.baseline_features)
        if pb.tolist() != paths.tolist() or cb != classes:
            raise SystemExit("The two features.npz files do not list the same images. Re-run eval_dinobloom.py for both.")
        sets["DINOv2 (original)"] = Xb
    learned = dict(sets)
    sets["Morphology (hand-made)"] = morph[names].fillna(morph[names].median()).to_numpy(np.float32)

    print("[2/9] UMAP")
    try:
        plot_umaps({k: embed_2d(v) for k, v in sets.items()}, y, classes, out)
    except ImportError:
        print("  skipped: run  pip install umap-learn")
    print("[3/9] factors of variation")
    factors_of_variation(sets, y, morph, out, rng)
    print("[4/9] classification")
    P, macro = classify(sets, y, classes, out, args.folds)
    correct_wrong(P, y, paths, classes, out)
    print("[5/9] class similarity")
    class_similarity(X, y, classes, out)
    print("[6/9] maturation")
    rho = maturation(X, y, classes, out, rng)
    print("[7/9] heterogeneity")
    heterogeneity(X, y, paths, classes, out, rng)
    print("[8/9] morphology statistics")
    morphology_stats(morph, names, y, classes, out)
    morphology_decoding(learned, morph, names, out, rng, args.folds)
    print("[9/9] attention maps and patch tokens")
    if args.checkpoint:
        subcellular(args, paths, y, classes, out, rng)
    else:
        print("  skipped: give --checkpoint to make these")

    (out / "summary.json").write_text(json.dumps({"macro_f1": macro, "maturation_spearman": rho}, indent=2))
    print("\nMacro F1:", {k: round(v, 3) for k, v in macro.items()})
    print("Note: file names carry no patient ID, so one patient's cells can be in both training and test folds. "
          "Scores may be optimistic, and p-values treat cells as independent.")
    print("Done:", out)


if __name__ == "__main__":
    main()
