"""Train and compare 3 CNN experiments with MLflow tracking, then export best model.

Run:
    python -m ml.train --epochs 6
"""
import argparse
import json
import os
import random
import time
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml import config as ml_cfg
from ml.model import build_model, count_parameters


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CertificateDataset(Dataset):
    def __init__(self, df: pd.DataFrame, images_dir: str, transform):
        self.paths = [os.path.join(images_dir, name) for name in df["filename"].tolist()]
        self.labels = df["label_idx"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


def get_transforms(augment: bool):
    eval_tf = transforms.Compose([
        transforms.Resize(ml_cfg.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(ml_cfg.IMAGENET_MEAN, ml_cfg.IMAGENET_STD),
    ])
    if not augment:
        return eval_tf, eval_tf
    train_tf = transforms.Compose([
        transforms.Resize(ml_cfg.IMG_SIZE),
        transforms.ColorJitter(brightness=0.06, contrast=0.06),
        transforms.RandomAffine(degrees=1.5, translate=(0.015, 0.015)),
        transforms.ToTensor(),
        transforms.Normalize(ml_cfg.IMAGENET_MEAN, ml_cfg.IMAGENET_STD),
    ])
    return train_tf, eval_tf


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    y_true, y_prob = [], []
    t0 = time.perf_counter()
    for xb, yb in loader:
        xb = xb.to(device)
        logits = model(xb)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        y_prob.extend(probs.tolist())
        y_true.extend(yb.numpy().tolist())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    y_true_arr = np.array(y_true)
    y_prob_arr = np.array(y_prob)
    y_pred_arr = (y_prob_arr >= ml_cfg.DEFAULT_THRESHOLD).astype(int)
    avg_ms = elapsed_ms / max(len(y_true_arr), 1)
    auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if len(set(y_true)) > 1 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "roc_auc": auc,
        "avg_latency_ms": float(avg_ms),
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred_arr).tolist(),
    }


def _save_curves(history: dict, out_path: str, title: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    ax1.set_title("Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.grid(alpha=0.25)
    ax2.plot(epochs, history["val_f1"], marker="s", color="#16a34a", label="Val F1")
    ax2.plot(epochs, history["val_acc"], marker="^", color="#1e6fff", label="Val Acc")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Validation Metrics")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(alpha=0.25)
    plt.suptitle(title, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _save_confusion_matrix(cm: list, out_path: str, title: str):
    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks([0, 1], ml_cfg.CLASS_NAMES)
    ax.set_yticks([0, 1], ml_cfg.CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            val = arr[i, j]
            color = "white" if val > arr.max() / 2 else "#0a1930"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def run_experiments(epochs: int = 6, batch_size: int = 32, seed: int = ml_cfg.RANDOM_SEED):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(ml_cfg.MANIFEST_PATH)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    os.makedirs(ml_cfg.MODELS_DIR, exist_ok=True)
    os.makedirs(ml_cfg.REPORTS_DIR, exist_ok=True)

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{os.path.join(ml_cfg.BASE_DIR, 'mlflow.db').replace(os.sep, '/')}")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("secure-doc-cnn-tamper-detection")

    experiments = [
        {"name": "exp1_baseline_cnn", "arch": "baseline_cnn", "lr": 1e-3, "dropout": 0.0,
         "base_channels": 16, "augment": False, "epochs": epochs},
        {"name": "exp2_tamper_cnn_bn", "arch": "tamper_cnn", "lr": 1e-3, "dropout": 0.3,
         "base_channels": 24, "augment": False, "epochs": epochs},
        {"name": "exp3_tamper_cnn_aug", "arch": "tamper_cnn", "lr": 8e-4, "dropout": 0.35,
         "base_channels": 24, "augment": True, "epochs": epochs},
    ]

    best = None
    summary_rows = []

    for exp in experiments:
        set_seed(seed)
        train_tf, eval_tf = get_transforms(exp["augment"])
        train_loader = DataLoader(CertificateDataset(train_df, ml_cfg.IMAGES_DIR, train_tf),
                                  batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(CertificateDataset(val_df, ml_cfg.IMAGES_DIR, eval_tf),
                                batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(CertificateDataset(test_df, ml_cfg.IMAGES_DIR, eval_tf),
                                 batch_size=batch_size, shuffle=False)

        model = build_model(exp["arch"], dropout=exp["dropout"], base_channels=exp["base_channels"]).to(device)
        n_params = count_parameters(model)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=exp["lr"])

        history = {"train_loss": [], "val_f1": [], "val_acc": []}
        best_val_f1 = -1.0
        best_state = None
        t_start = time.perf_counter()

        with mlflow.start_run(run_name=exp["name"]) as run:
            mlflow.log_params({
                "arch": exp["arch"],
                "lr": exp["lr"],
                "dropout": exp["dropout"],
                "base_channels": exp["base_channels"],
                "augment": exp["augment"],
                "epochs": exp["epochs"],
                "batch_size": batch_size,
                "img_size": f"{ml_cfg.IMG_SIZE[0]}x{ml_cfg.IMG_SIZE[1]}",
                "seed": seed,
                "device": str(device),
                "train_samples": len(train_df),
                "val_samples": len(val_df),
                "test_samples": len(test_df),
                "num_params": n_params,
            })

            for epoch in range(1, exp["epochs"] + 1):
                model.train()
                total_loss = 0.0
                for xb, yb in train_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(xb), yb)
                    loss.backward()
                    optimizer.step()
                    total_loss += float(loss.item()) * len(yb)
                avg_loss = total_loss / len(train_df)
                val_metrics = evaluate(model, val_loader, device)

                history["train_loss"].append(avg_loss)
                history["val_f1"].append(val_metrics["f1"])
                history["val_acc"].append(val_metrics["accuracy"])

                mlflow.log_metrics({
                    "train_loss": avg_loss,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_f1": val_metrics["f1"],
                    "val_roc_auc": val_metrics["roc_auc"],
                }, step=epoch)

                if val_metrics["f1"] >= best_val_f1:
                    best_val_f1 = val_metrics["f1"]
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            train_secs = time.perf_counter() - t_start
            model.load_state_dict(best_state)
            test_metrics = evaluate(model, test_loader, device)

            mlflow.log_metrics({
                "test_accuracy": test_metrics["accuracy"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_roc_auc": test_metrics["roc_auc"],
                "avg_inference_ms": test_metrics["avg_latency_ms"],
                "train_duration_sec": train_secs,
            })

            curve_path = os.path.join(ml_cfg.REPORTS_DIR, f"{exp['name']}_curves.png")
            cm_path = os.path.join(ml_cfg.REPORTS_DIR, f"{exp['name']}_cm.png")
            _save_curves(history, curve_path, exp["name"])
            _save_confusion_matrix(test_metrics["confusion_matrix"], cm_path, f"{exp['name']} Test CM")

            ckpt_path = os.path.join(ml_cfg.REPORTS_DIR, f"{exp['name']}.pt")
            torch.save({
                "state_dict": best_state,
                "arch": exp["arch"],
                "dropout": exp["dropout"],
                "base_channels": exp["base_channels"],
                "img_size": list(ml_cfg.IMG_SIZE),
                "class_names": ml_cfg.CLASS_NAMES,
            }, ckpt_path)

            mlflow.log_artifact(curve_path)
            mlflow.log_artifact(cm_path)
            mlflow.log_artifact(ckpt_path, artifact_path="model")

            row = {
                "name": exp["name"],
                "run_id": run.info.run_id,
                "arch": exp["arch"],
                "num_params": n_params,
                "test_accuracy": round(test_metrics["accuracy"], 4),
                "test_precision": round(test_metrics["precision"], 4),
                "test_recall": round(test_metrics["recall"], 4),
                "test_f1": round(test_metrics["f1"], 4),
                "test_roc_auc": round(test_metrics["roc_auc"], 4),
                "avg_inference_ms": round(test_metrics["avg_latency_ms"], 3),
                "train_duration_sec": round(train_secs, 2),
                "confusion_matrix": test_metrics["confusion_matrix"],
            }
            summary_rows.append(row)
            print(f"[{exp['name']}] F1={row['test_f1']:.4f} Acc={row['test_accuracy']:.4f} "
                  f"AUC={row['test_roc_auc']:.4f} latency={row['avg_inference_ms']:.2f}ms "
                  f"({train_secs:.1f}s)")

            if best is None or row["test_f1"] > best["row"]["test_f1"] or (
                row["test_f1"] == best["row"]["test_f1"] and row["test_roc_auc"] > best["row"]["test_roc_auc"]
            ):
                best = {"row": row, "exp": exp, "state_dict": best_state, "metrics": test_metrics}

    # Export winning model to models/
    exported_model_path = os.path.join(ml_cfg.MODELS_DIR, "tamper_cnn.pt")
    torch.save({
        "state_dict": best["state_dict"],
        "arch": best["exp"]["arch"],
        "dropout": best["exp"]["dropout"],
        "base_channels": best["exp"]["base_channels"],
        "img_size": list(ml_cfg.IMG_SIZE),
        "class_names": ml_cfg.CLASS_NAMES,
    }, exported_model_path)

    metadata = {
        "model_version": f"{best['exp']['name']}-v1.0",
        "mlflow_run_id": best["row"]["run_id"],
        "mlflow_experiment": "secure-doc-cnn-tamper-detection",
        "arch": best["exp"]["arch"],
        "base_channels": best["exp"]["base_channels"],
        "dropout": best["exp"]["dropout"],
        "img_size": list(ml_cfg.IMG_SIZE),
        "class_names": ml_cfg.CLASS_NAMES,
        "threshold": ml_cfg.DEFAULT_THRESHOLD,
        "num_params": best["row"]["num_params"],
        "dataset_total": int(len(df)),
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "metrics": {
            "test_accuracy": best["row"]["test_accuracy"],
            "test_precision": best["row"]["test_precision"],
            "test_recall": best["row"]["test_recall"],
            "test_f1": best["row"]["test_f1"],
            "test_roc_auc": best["row"]["test_roc_auc"],
            "avg_inference_ms": best["row"]["avg_inference_ms"],
        },
        "experiments_comparison": summary_rows,
    }
    meta_path = os.path.join(ml_cfg.MODELS_DIR, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(os.path.join(ml_cfg.REPORTS_DIR, "experiment_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)

    print(f"\nWinner: {metadata['model_version']} (F1={best['row']['test_f1']:.4f})")
    print(f"Exported checkpoint: {exported_model_path}")
    print(f"Exported metadata:   {meta_path}")
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Train CNN models with MLflow tracking.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=ml_cfg.RANDOM_SEED)
    args = parser.parse_args()
    run_experiments(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)


if __name__ == "__main__":
    main()
