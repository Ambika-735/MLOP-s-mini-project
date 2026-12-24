"""Dataset EDA & statistical justification (ANOVA F-test, PCA, sample grid).

Produces presentation-ready figures and JSON summary in reports/:
  - reports/eda_summary.json
  - reports/sample_grid.png
  - reports/pca_analysis.png
  - reports/anova_features.png

Run:
    python -m ml.eda
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler

from ml import config as ml_cfg

FEATURE_COLS = [
    "file_size_bytes", "mean_intensity", "std_intensity",
    "red_mean", "green_mean", "blue_mean", "edge_density", "entropy",
]


def run_eda(manifest_path: str = ml_cfg.MANIFEST_PATH,
            images_dir: str = ml_cfg.IMAGES_DIR,
            reports_dir: str = ml_cfg.REPORTS_DIR) -> dict:
    os.makedirs(reports_dir, exist_ok=True)
    df = pd.read_csv(manifest_path)

    # ANOVA F-test across derived image features
    X = df[FEATURE_COLS].values
    y = df["label_idx"].values
    X_scaled = StandardScaler().fit_transform(X)
    f_vals, p_vals = f_classif(X_scaled, y)
    anova_table = [
        {"feature": feat, "f_score": round(float(f), 3), "p_value": float(p)}
        for feat, f, p in sorted(zip(FEATURE_COLS, f_vals, p_vals), key=lambda t: -t[1])
    ]

    # PCA explained variance & 2D projection
    pca = PCA(n_components=min(len(FEATURE_COLS), 6), random_state=ml_cfg.RANDOM_SEED)
    coords = pca.fit_transform(X_scaled)
    explained = [round(float(v), 4) for v in pca.explained_variance_ratio_]

    # Plot 1: ANOVA F-scores
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels = [r["feature"] for r in anova_table][::-1]
    scores = [r["f_score"] for r in anova_table][::-1]
    ax.barh(labels, scores, color="#1e6fff")
    ax.set_xlabel("ANOVA F-statistic (AUTHENTIC vs TAMPERED)")
    ax.set_title("Feature Discriminative Power (ANOVA F-Test)")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(os.path.join(reports_dir, "anova_features.png"), dpi=140)
    plt.close(fig)

    # Plot 2: PCA 2D scatter + explained variance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for cls_idx, cls_name, color in [(0, "AUTHENTIC", "#16a34a"), (1, "TAMPERED", "#dc2626")]:
        mask = y == cls_idx
        ax1.scatter(coords[mask, 0], coords[mask, 1], s=14, alpha=0.55, label=cls_name, color=color)
    ax1.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% var)")
    ax1.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% var)")
    ax1.set_title("PCA 2D Projection of Certificate Features")
    ax1.legend()
    ax1.grid(alpha=0.2)

    cumvar = np.cumsum(explained) * 100.0
    ax2.bar(range(1, len(explained) + 1), np.array(explained) * 100.0, color="#1e6fff", alpha=0.75, label="Individual")
    ax2.plot(range(1, len(cumvar) + 1), cumvar, color="#0a1930", marker="o", label="Cumulative")
    ax2.set_xlabel("Principal Component")
    ax2.set_ylabel("Explained Variance (%)")
    ax2.set_title("PCA Scree / Cumulative Variance")
    ax2.legend()
    ax2.grid(alpha=0.2)
    plt.tight_layout()
    fig.savefig(os.path.join(reports_dir, "pca_analysis.png"), dpi=140)
    plt.close(fig)

    # Plot 3: Sample grid (4 authentic, 4 tampered across distinct tamper types)
    auth_samples = df[df["label"] == "AUTHENTIC"].head(4)
    tamp_samples = df[df["label"] == "TAMPERED"].drop_duplicates("tamper_type").head(4)
    samples = pd.concat([auth_samples, tamp_samples], ignore_index=True)

    fig, axes = plt.subplots(2, 4, figsize=(11, 5.4))
    for ax, (_, row) in zip(axes.ravel(), samples.iterrows()):
        img = Image.open(os.path.join(images_dir, row["filename"])).convert("RGB")
        ax.imshow(img)
        title = row["label"] if row["tamper_type"] == "none" else f"TAMPERED\n({row['tamper_type']})"
        color = "#16a34a" if row["label"] == "AUTHENTIC" else "#dc2626"
        ax.set_title(title, fontsize=9, color=color, fontweight="bold")
        ax.axis("off")
    plt.suptitle("Synthetic Certificate Dataset Samples (128x128 RGB)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(reports_dir, "sample_grid.png"), dpi=140)
    plt.close(fig)

    summary = {
        "total_instances": int(len(df)),
        "class_counts": df["label"].value_counts().to_dict(),
        "split_counts": df["split"].value_counts().to_dict(),
        "tamper_type_counts": df["tamper_type"].value_counts().to_dict(),
        "null_count": int(df.isna().sum().sum()),
        "image_size": list(ml_cfg.IMG_SIZE),
        "pca_explained_variance_ratio": explained,
        "anova_top_features": anova_table,
    }
    out_path = os.path.join(reports_dir, "eda_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"EDA complete: {summary['total_instances']} samples, null_count={summary['null_count']}")
    print(f"Top ANOVA feature: {anova_table[0]['feature']} (F={anova_table[0]['f_score']})")
    print(f"Reports saved to: {reports_dir}")
    return summary


if __name__ == "__main__":
    run_eda()
