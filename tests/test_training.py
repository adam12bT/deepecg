"""Train and evaluate a tiny model on synthetic data, so CI covers the training path."""

import numpy as np
import pytest

from eeg_data import ARCHIVE_HISTORY, CLASS_LABELS, FEATURE_NAMES, HISTORY
from sleepops.dataset import load_dataset
from sleepops.files import write_json

pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")
from sleepops.training import TrainingConfig, evaluate, fit

EPOCHS = HISTORY + 50
ONSET = HISTORY + 28  # Index of the first epoch in the second Wake run.


def synthetic_archive(path):
    rng = np.random.default_rng(495)
    stages = np.asarray([0] * 4 + ([1, 2, 2, 3, 3, 4] * EPOCHS)[:ONSET - 4] + [0] * 4 + [2] * (EPOCHS - ONSET - 4))
    splits = ["train"] * 6 + ["validation"] * 2 + ["test"] * 2
    ends = 30 * np.arange(1, EPOCHS + 1)
    onset = 30 * ONSET
    rows = np.arange(ARCHIVE_HISTORY - 1, ONSET)
    rows = rows[stages[rows] != 0]
    state, forecast = [], []
    for number, split in enumerate(splits):
        features = (rng.normal(size=(EPOCHS, len(FEATURE_NAMES))) + stages[:, None]).astype(np.float32)
        state.append((features, np.full(EPOCHS, f"R{number}"), np.full(EPOCHS, f"S{number}"), np.full(EPOCHS, split)))
        forecast.append((np.stack([features[row - ARCHIVE_HISTORY + 1:row + 1] for row in rows]),
                         np.full(len(rows), f"R{number}"), np.full(len(rows), f"S{number}"), np.full(len(rows), split)))
    x_state, state_record, state_subject, state_split = map(np.concatenate, zip(*state))
    x_forecast, forecast_record, forecast_subject, forecast_split = map(np.concatenate, zip(*forecast))
    count = len(splits)
    np.savez_compressed(
        path, schema_version=2, epoch_sec=30, history_epochs=ARCHIVE_HISTORY, wake_minimum_sec=120, horizon_min=60,
        sampling_hz=100, channel="EEG Fpz-Cz", feature_names=np.asarray(FEATURE_NAMES),
        record_id=np.asarray([f"R{i}" for i in range(count)]),
        record_subject_id=np.asarray([f"S{i}" for i in range(count)]), record_split=np.asarray(splits),
        X_state=x_state, y_stage=np.tile(stages, count), y_state=np.tile((stages != 0).astype(np.int8), count),
        state_record_id=state_record, state_subject_id=state_subject, state_split=state_split,
        state_epoch_end_sec=np.tile(ends, count), X_forecast=x_forecast,
        y_forecast_min=np.tile((onset - ends[rows]) / 60, count).astype(np.float32),
        forecast_wake_onset_sec=np.full(len(rows) * count, onset), forecast_record_id=forecast_record,
        forecast_subject_id=forecast_subject, forecast_split=forecast_split,
        forecast_epoch_end_sec=np.tile(ends[rows], count))


def test_fit_and_evaluate_on_a_small_stage_labelled_archive(tmp_path):
    archive = tmp_path / "archive.npz"
    synthetic_archive(archive)
    data, manifest = load_dataset(archive)
    checkpoint, device, log = fit(data, archive, tmp_path / "run", TrainingConfig(max_epochs=1, batch_size=32), "cpu")
    assert log["best_epoch"] == 1 and log["checkpoint_causality_max_change"] < 1e-5
    for split in ("validation", "test"):
        report = evaluate(data, checkpoint, tmp_path / "run", device, split=split)
        assert report["subjects"] == 2 and report["state_epochs"] == 2 * EPOCHS
        assert report["state_short_history_epochs"] == 2 * (HISTORY - 1)
        assert np.sum(report["stages"]["confusion_matrix"]) == 2 * EPOCHS
        assert report["forecast_classes"] == list(CLASS_LABELS)
        assert report["forecast_short_history_windows"] == 2 * (HISTORY - ARCHIVE_HISTORY)
        assert np.isfinite(report["forecast"]["shared_model"]["multiclass_log_loss"])


def test_dataset_lineage_survives_a_relabelled_base(tmp_path):
    from deploy.training_space.datasets import DatasetStore

    original, relabelled, other = "a" * 64, "b" * 64, "c" * 64
    lock = tmp_path / "dataset.json"
    write_json(lock, {"archive_sha256": relabelled})
    for key in (relabelled, other):
        write_json(tmp_path / "versions/releases" / key / "version.json", {"id": key, "heldOutAnchor": original})
    store = DatasetStore(tmp_path, tmp_path / "versions", "owner/bucket", lock)
    assert store.anchor(relabelled) == store.anchor(original) == store.anchor(other) == original
    assert store.anchor("d" * 64) is None
