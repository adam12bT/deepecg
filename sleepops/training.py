"""Shared-model fitting and split-specific evaluation for SleepOps."""

from dataclasses import dataclass
import os
import random

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, log_loss, roc_auc_score
import torch

from eeg_data import CLASS_LABELS, LIMITS_MIN, N_CLASSES


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 495
    max_epochs: int = 20
    patience: int = 5
    batch_size: int = 512
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    dropout: float = 0.1


def init_training(seed, requested_device="auto"):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if requested_device != "cpu" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Keep float32 evaluation comparable across full windows and short prefixes.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        return torch.device("cuda")
    return torch.device("cpu")



def fit(data, archive_path, output_dir, config, requested_device="auto", on_epoch=None):
    from sleepops.stage_pipeline import fit as fit_two_stage
    return fit_two_stage(data, archive_path, output_dir, config, requested_device, on_epoch)


def detection_metrics(y, predicted):
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, labels=[0, 1], average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }


def forecast_metrics(y, probabilities):
    metrics = {
        "multiclass_log_loss": float(log_loss(y, probabilities, labels=np.arange(N_CLASSES))),
        "within_hour_brier": float(np.mean(((1 - probabilities[:, -1]) - (y != N_CLASSES - 1)) ** 2)),
    }
    for index, minutes in enumerate(LIMITS_MIN):
        observed = y <= index
        predicted = probabilities[:, :index + 1].sum(axis=1)
        metrics[f"within_{minutes}_brier"] = float(np.mean((predicted - observed) ** 2))
        if 0 < observed.sum() < len(observed):
            metrics[f"within_{minutes}_auroc"] = float(roc_auc_score(observed, predicted))
    return metrics


def plot_forecast(probabilities, prior, true_class, record, end_seconds):
    fig, ax = plt.subplots(figsize=(11, 4.2), layout="constrained")
    bins = np.arange(N_CLASSES)
    ax.axvspan(true_class - 0.48, true_class + 0.48, color="#d0ecda", label="Observed class")
    ax.bar(bins - 0.18, probabilities, 0.36, color="#2359a1", label="CNN–Transformer")
    ax.bar(bins + 0.18, prior, 0.36, color="#8396a5", label="Training class distribution")
    ax.set(xticks=bins, xticklabels=CLASS_LABELS, ylabel="Probability",
           title=f"Held-out recording {record} · prediction at {end_seconds / 60:g} minutes")
    ax.tick_params(axis="x", labelrotation=35)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    return fig


def evaluate(data, checkpoint, output_dir, device, *, split):
    from sleepops.stage_pipeline import evaluate as evaluate_two_stage
    return evaluate_two_stage(data, checkpoint, output_dir, device, split=split)
