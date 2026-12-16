"""Two-stage sleep classification and awakening forecasting."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import json
import time

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from eeg_data import (
    CLASS_LABELS, FEATURE_NAMES, HISTORY, N_CLASSES, N_STAGES, STAGE_NAMES,
    evaluation_histories, forecast_histories, fit_normalization, normalize,
)
from eeg_model import SleepStageClassifier, SleepStageForecastPipeline, load_checkpoint, verify_causality
from sleepops.files import sha256
from sleepops.training import detection_metrics, forecast_metrics, init_training, plot_forecast


STAGE_FOLDS = 5
IGNORED = -100


def stage_weights(labels, device):
    counts = np.bincount(labels, minlength=N_STAGES)
    if np.any(counts == 0):
        raise ValueError("Every sleep stage must have training examples.")
    weights = np.sqrt(counts.sum() / (N_STAGES * counts))
    return torch.as_tensor(weights, dtype=torch.float32, device=device)


def gather_features(data, indices, last, mean, scale):
    valid = np.arange(HISTORY) <= last[:, None]
    features = normalize(data.arrays["X_state"][indices], mean, scale)
    features[~valid] = 0
    return features, valid


def stage_windows(data, split, mean, scale):
    """Causal history, stage targets, and last valid position for every scored epoch in a split."""
    a = data.arrays
    indices, last, rows = evaluation_histories(data, split)
    features, valid = gather_features(data, indices, last, mean, scale)
    targets = np.where(valid, a["y_stage"][indices], IGNORED).astype(np.int64)
    return features, targets, last, rows


def train_stage_epoch(model, loader, optimizer, weights, device):
    model.train()
    total = 0.0
    seen = 0
    for features, labels in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(features).flatten(0, 1), labels.flatten(), weight=weights,
                               ignore_index=IGNORED)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += float(loss.detach()) * len(labels)
        seen += len(labels)
    return total / seen


@torch.inference_mode()
def stage_logits(model, features, device, batch_size=2048):
    """Logits for every position of every window."""
    model.eval()
    return torch.cat([
        model(torch.as_tensor(features[start:start + batch_size], device=device)).cpu()
        for start in range(0, len(features), batch_size)
    ])


def stage_probabilities(model, features, device):
    return stage_logits(model, features, device).softmax(dim=-1).numpy().astype(np.float32)


def fit_stage_model(features, labels, epochs, config, device, validation=None, *, log=False):
    model = SleepStageClassifier(config.dropout).to(device)
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(features), torch.from_numpy(labels)),
                        batch_size=config.batch_size, shuffle=True, generator=generator,
                        pin_memory=device.type == "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay, fused=device.type == "cuda")
    weights = stage_weights(labels[labels != IGNORED], device)
    history = []
    best_epoch = epochs
    best_loss = float("inf")
    best_state = None
    for epoch in range(1, epochs + 1):
        train_loss = train_stage_epoch(model, loader, optimizer, weights, device)
        if validation is None:
            history.append(train_loss)
            if log:
                print(f"stage epoch {epoch:2d} | training weighted CE {train_loss:.5f}", flush=True)
            continue
        val_x, val_y, val_last = validation
        positions = np.arange(len(val_x))
        logits = stage_logits(model, val_x, device)[positions, val_last]
        val_loss = F.cross_entropy(logits, torch.from_numpy(val_y[positions, val_last])).item()
        history.append({"epoch": epoch, "train_ce": train_loss, "val_ce": val_loss})
        if log:
            print(f"stage epoch {epoch:2d} | training weighted CE {train_loss:.5f} | "
                  f"validation CE {val_loss:.5f}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best_loss, history


def forecast_windows(data, split, mean, scale):
    """Causal history, last valid position, and archive row for every forecast window in a split."""
    indices, last, rows = forecast_histories(data, split)
    return gather_features(data, indices, last, mean, scale)[0], last, rows


def forecast_inputs(features, probabilities):
    """Join EEG with stage probabilities computed inside the same window, as in serving."""
    return np.concatenate((features, probabilities), axis=-1)


def out_of_fold_stage_predictions(features, labels, subjects, windows, window_subjects, epochs, config, device):
    subject_count = len(np.unique(subjects))
    if subject_count < 2:
        raise ValueError("Cross-fitting sleep-stage features needs at least two training subjects.")
    splits = GroupKFold(n_splits=min(STAGE_FOLDS, subject_count))
    output = np.full((*windows.shape[:2], N_STAGES), np.nan, dtype=np.float32)
    for fold, (training, held_out) in enumerate(splits.split(features, groups=subjects), 1):
        classifier, _, _, _ = fit_stage_model(features[training], labels[training], epochs, config, device)
        selected = np.isin(window_subjects, np.unique(subjects[held_out]))
        if selected.any():
            output[selected] = stage_probabilities(classifier, windows[selected], device)
        print(f"Generated out-of-fold sleep-stage probabilities for fold {fold}.", flush=True)
    if not np.isfinite(output).all():
        raise ValueError("Some training forecast windows have no out-of-fold stage probabilities.")
    return output


def fit(data, archive_path, output_dir, config, requested_device="auto", on_epoch=None):
    a = data.arrays
    if "y_stage" not in a:
        raise ValueError("This archive has only binary sleep labels. Rerun the preprocessing notebook for stage labels.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = init_training(config.seed, requested_device)
    mean, scale = fit_normalization(data)
    train_x, train_y, _, train_rows = stage_windows(data, "train", mean, scale)
    val_x, val_y, val_last, _ = stage_windows(data, "validation", mean, scale)
    train_subjects = a["state_subject_id"][train_rows]
    _, stage_epoch, stage_val_loss, stage_history = fit_stage_model(
        train_x, train_y, config.max_epochs, config, device, (val_x, val_y, val_last), log=True,
    )
    train_windows, train_last, forecast_train = forecast_windows(data, "train", mean, scale)
    val_windows, val_window_last, forecast_val = forecast_windows(data, "validation", mean, scale)
    train_probabilities = out_of_fold_stage_predictions(
        train_x, train_y, train_subjects, train_windows, a["forecast_subject_id"][forecast_train],
        stage_epoch, config, device,
    )
    final_stage, _, _, _ = fit_stage_model(train_x, train_y, stage_epoch, config, device)
    final_logits = stage_logits(final_stage, val_x, device)[np.arange(len(val_x)), val_last]
    stage_val_loss = F.cross_entropy(final_logits, torch.from_numpy(val_y[np.arange(len(val_x)), val_last])).item()

    forecast_x = forecast_inputs(train_windows, train_probabilities)
    forecast_y = data.forecast_classes[forecast_train]
    val_forecast_x = forecast_inputs(val_windows, stage_probabilities(final_stage, val_windows, device))
    val_forecast_y = data.forecast_classes[forecast_val]
    dataset = DataLoader(TensorDataset(torch.from_numpy(forecast_x), torch.from_numpy(train_last),
                                       torch.from_numpy(forecast_y)),
                         batch_size=config.batch_size, shuffle=True,
                         generator=torch.Generator().manual_seed(config.seed + 1),
                         pin_memory=device.type == "cuda")
    model = SleepStageForecastPipeline(config.dropout).to(device)
    model.stage_classifier.load_state_dict(final_stage.state_dict())
    for parameter in model.stage_classifier.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.forecaster.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay, fused=device.type == "cuda")
    validation_tensor = torch.from_numpy(val_forecast_y).to(device)
    validation_x_tensor = torch.from_numpy(val_forecast_x).to(device)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    validation_last = torch.from_numpy(val_window_last).to(device)
    probe = torch.as_tensor(val_windows[val_window_last == HISTORY - 1][:3], device=device)
    causal_change = verify_causality(model, probe)
    print(f"Training the awakening forecaster on {hardware}; stage classifier selected epoch {stage_epoch}.",
          flush=True)

    archive_hash = sha256(archive_path)
    best = float("inf")
    best_epoch = 0
    checkpoint = output_dir / "best_checkpoint.pt"
    history = []
    for epoch in range(1, config.max_epochs + 1):
        started = time.perf_counter()
        model.train()
        loss_sum = 0.0
        examples = 0
        for features, last, labels in dataset:
            features, last, labels = features.to(device), last.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model.forecaster(features, last), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.forecaster.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            examples += len(labels)
        train_loss = loss_sum / examples
        model.eval()
        with torch.inference_mode():
            val_logits = torch.cat([
                model.forecaster(features, last).cpu()
                for features, last in zip(validation_x_tensor.split(1024), validation_last.split(1024))
            ])
        val_loss = F.cross_entropy(val_logits, validation_tensor.cpu()).item()
        history_row = {"epoch": epoch, "train_stage_ce": stage_history[stage_epoch - 1]["train_ce"],
                       "train_forecast_ce": train_loss, "val_stage_ce": stage_val_loss,
                       "val_forecast_ce": val_loss, "val_mean": (stage_val_loss + val_loss) / 2,
                       "seconds": round(time.perf_counter() - started, 2)}
        history.append(history_row)
        print(f"{epoch:2d} | stage CE {stage_val_loss:.5f} | training forecast CE {train_loss:.5f} | "
              f"validation forecast CE {val_loss:.5f} | {history_row['seconds']:.1f} s", flush=True)
        if on_epoch is not None:
            on_epoch(history_row)
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({
                "version": 4, "history_epochs": HISTORY, "forecast_classes": list(CLASS_LABELS),
                "dropout": config.dropout, "model_state": model.state_dict(),
                "feature_names": list(FEATURE_NAMES), "stage_names": list(STAGE_NAMES),
                "feature_mean": torch.from_numpy(mean), "feature_scale": torch.from_numpy(scale),
                "stage_best_epoch": stage_epoch, "best_epoch": best_epoch, "state_threshold": 0.5,
                "validation_score": best, "archive_sha256": archive_hash,
                "test_records": a["record_id"][a["record_split"] == "test"].tolist(),
            }, temporary)
            temporary.replace(checkpoint)
        if epoch - best_epoch >= config.patience:
            break

    change = verify_causality(load_checkpoint(checkpoint, device)[0], probe)
    log = {
        "config": asdict(config), "hardware": hardware, "torch_version": str(torch.__version__),
        "precision": "float32", "stage_history": stage_history, "history": history,
        "stage_best_epoch": stage_epoch, "best_epoch": best_epoch, "best_validation_mean": best,
        "archive_sha256": archive_hash, "stage_oof_folds": min(STAGE_FOLDS, len(np.unique(train_subjects))),
        "checkpoint_causality_max_change": change,
    }
    (output_dir / "training_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    return checkpoint, device, log


def evaluate(data, checkpoint, output_dir, device, *, split):
    if split not in {"validation", "test"}:
        raise ValueError("Evaluation requires the validation or test split.")
    a = data.arrays
    if "y_stage" not in a:
        raise ValueError("This archive does not contain sleep-stage labels.")
    model, mean, scale, payload = load_checkpoint(checkpoint, device)
    state_x, _, last, state_rows = stage_windows(data, split, mean, scale)
    probabilities = stage_probabilities(model.stage_classifier, state_x, device)[np.arange(len(last)), last]
    stage_y = a["y_stage"][state_rows].astype(int)
    state_y = a["y_state"][state_rows].astype(int)
    predicted_stage = probabilities.argmax(axis=1)
    predicted_state = (1 - probabilities[:, 0] >= payload["state_threshold"]).astype(int)
    train = a["state_split"] == "train"
    from sklearn.linear_model import LogisticRegression

    logistic = LogisticRegression(max_iter=1000)
    logistic.fit(normalize(a["X_state"][train], mean, scale), a["y_state"][train])
    binary_predictions = logistic.predict(normalize(a["X_state"][state_rows], mean, scale))
    windows, window_last, rows = forecast_windows(data, split, mean, scale)
    forecast_y = data.forecast_classes[rows]
    with torch.inference_mode():
        logits = torch.cat([model(batch.to(device), last=positions.to(device))[1].cpu() for batch, positions in zip(
            torch.from_numpy(windows).split(1024), torch.from_numpy(window_last).split(1024))])
    forecast_prob = logits.double().softmax(dim=-1).numpy()
    counts = np.bincount(data.forecast_classes[a["forecast_split"] == "train"], minlength=N_CLASSES)
    prior = counts / counts.sum()
    baseline = np.broadcast_to(prior, forecast_prob.shape)
    included = a["record_split"] == split
    result = {
        "split": split, "archive_sha256": payload["archive_sha256"], "selected_epoch": payload["best_epoch"],
        "subjects": len(set(a["record_subject_id"][included])), "recordings": int(included.sum()),
        "state_epochs": len(state_rows), "state_short_history_epochs": int((last < HISTORY - 1).sum()),
        "forecast_windows": len(rows), "history_epochs": HISTORY, "forecast_classes": list(CLASS_LABELS),
        "forecast_short_history_windows": int((window_last < HISTORY - 1).sum()),
        "awakenings_within_hour": int((forecast_y != N_CLASSES - 1).sum()),
        "stages": {"names": list(STAGE_NAMES),
                   "log_loss": float(F.cross_entropy(torch.from_numpy(np.log(
                       np.maximum(probabilities, np.finfo(np.float32).tiny))),
                       torch.from_numpy(stage_y)).item()),
                   "balanced_accuracy": float(balanced_accuracy_score(stage_y, predicted_stage)),
                   "macro_f1": float(f1_score(stage_y, predicted_stage, labels=np.arange(N_STAGES),
                                               average="macro", zero_division=0)),
                   "confusion_matrix": confusion_matrix(stage_y, predicted_stage, labels=np.arange(N_STAGES)).tolist(),
                   "class_counts": np.bincount(stage_y, minlength=N_STAGES).tolist()},
        "state": {"shared_model": detection_metrics(state_y, predicted_state),
                  "logistic_regression": detection_metrics(state_y, binary_predictions)},
        "forecast": {"shared_model": forecast_metrics(forecast_y, forecast_prob),
                     "training_class_distribution": forecast_metrics(forecast_y, baseline),
                     "train_class_counts": counts.tolist()},
    }
    if split == "test":
        records = a["forecast_record_id"][rows]
        record = min(records)
        locations = np.flatnonzero(records == record)
        locations = locations[np.argsort(a["forecast_epoch_end_sec"][rows[locations]])]
        index = locations[len(locations) // 2]
        row = rows[index]
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fig = plot_forecast(forecast_prob[index], prior, int(forecast_y[index]), record,
                            int(a["forecast_epoch_end_sec"][row]))
        fig.savefig(output_dir / "heldout_forecast.png", dpi=160)
        import matplotlib.pyplot as plt

        plt.close(fig)
        result["plot_example"] = {
            "record_id": str(record), "window_end_sec": int(a["forecast_epoch_end_sec"][row]),
            "observed_minutes": float(a["y_forecast_min"][row]), "observed_class": int(forecast_y[index]),
            "probabilities": forecast_prob[index].tolist(),
        }
    return result
