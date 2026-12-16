from pathlib import Path
import shutil

import numpy as np
import pytest

from eeg_data import HISTORY, evaluation_histories, forecast_histories, load_archive
from sleepops.dataset import load_dataset
from sleepops.files import read_json, write_json
from sleepops.monitor import DriftMonitor, build_reference
from sleepops.registry import activate, champion, check_quality, promote, validate_bundle
from sleepops.training import TrainingConfig, fit


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "registry"
POLICY = ROOT / "configs" / "promotion.json"


@pytest.fixture(scope="module")
def locked_data():
    return load_dataset(ROOT / "sleep_edf_wake_data.npz", ROOT / "configs" / "dataset.json")


@pytest.mark.dataset
def test_unlabelled_archive_can_be_read_but_not_trained(tmp_path, locked_data):
    arrays = {key: value for key, value in locked_data[0].arrays.items() if key != "y_stage"}
    path = tmp_path / "schema-v1.npz"
    np.savez_compressed(path, **{**arrays, "schema_version": np.asarray(1)})

    data, manifest = load_dataset(path)

    assert all("stage_counts" not in split for split in manifest["splits"].values())
    with pytest.raises(ValueError, match="only binary sleep labels"):
        fit(data, path, tmp_path / "run", TrainingConfig(max_epochs=1), "cpu")


@pytest.mark.dataset
def test_locked_splits_and_forecast_counts(locked_data):
    data, manifest = locked_data
    assert sum(split["subjects"] for split in manifest["splits"].values()) == 78
    assert sum(split["recordings"] for split in manifest["splits"].values()) == 153
    assert manifest["splits"]["test"]["state_epoch_counts"] == [13337, 27123]
    assert sum(manifest["splits"]["test"]["forecast_class_counts"]) == 6365
    assert manifest["splits"]["test"]["stage_counts"] == [13337, 4335, 14204, 3176, 5408]
    no_onset = data.arrays["forecast_wake_onset_sec"] == -1
    assert np.all(data.forecast_bins[no_onset] == 12) and np.all(data.forecast_classes[no_onset] == 3)
    minutes = data.arrays["y_forecast_min"]
    for index, limit in enumerate((15, 30, 60)):
        np.testing.assert_array_equal(data.forecast_classes <= index, ~no_onset & (minutes < limit))


@pytest.mark.dataset
def test_long_histories_are_contiguous_and_extend_the_archived_windows(locked_data):
    a = locked_data[0].arrays
    _, last, rows = evaluation_histories(locked_data[0], "test")
    assert len(rows) == 40460 and last.max() == HISTORY - 1
    indices, last, rows = forecast_histories(locked_data[0], "test")
    np.testing.assert_array_equal(rows, np.flatnonzero(a["forecast_split"] == "test"))
    for history, end, row in list(zip(indices, last, rows))[::97]:
        history = history[:end + 1]
        assert set(a["state_record_id"][history]) == {a["forecast_record_id"][row]}
        assert np.all(np.diff(a["state_epoch_end_sec"][history]) == 30)
        assert a["state_epoch_end_sec"][history[-1]] == a["forecast_epoch_end_sec"][row]
        np.testing.assert_allclose(a["X_state"][history[-10:]], a["X_forecast"][row], rtol=1e-6)


@pytest.mark.dataset
def test_mixed_channel_archive_keeps_per_record_provenance(tmp_path, locked_data):
    data, _ = locked_data
    arrays = dict(data.arrays)
    count = len(arrays["record_id"])
    channels = np.full(count, "EEG Fpz-Cz")
    sources = np.full(count, "sleep-edf-sleep-cassette")
    rates = np.full(count, 100, dtype=np.int64)
    channels[0] = "EEG C4-M1"
    sources[0] = "hmc-sleep-staging"
    rates[0] = 256
    arrays.update({
        "channel": np.asarray("mixed; see record_channel"),
        "record_channel": channels,
        "record_source": sources,
        "record_native_sampling_hz": rates,
    })
    path = tmp_path / "mixed-source.npz"
    np.savez_compressed(path, **arrays)

    loaded = load_archive(path, verbose=False)

    assert loaded.arrays["record_channel"][0] == "EEG C4-M1"
    assert loaded.arrays["record_source"][0] == "hmc-sleep-staging"
    assert loaded.arrays["record_native_sampling_hz"][0] == 256


@pytest.mark.dataset
def test_rejects_wrong_data_version(tmp_path, locked_data):
    _, manifest = locked_data
    lock = tmp_path / "lock.json"
    write_json(lock, {**manifest, "archive_sha256": "f" * 64})
    with pytest.raises(ValueError, match="Archive SHA-256"):
        load_dataset(ROOT / "sleep_edf_wake_data.npz", lock)


@pytest.mark.dataset
def test_feature_drift_is_aggregate_and_requires_enough_windows(locked_data):
    data, manifest = locked_data
    reference = build_reference(data, manifest["archive_sha256"])
    train = data.arrays["state_split"] == "train"
    assert all(sum(row["counts"]) == int(train.sum()) for row in reference["features"])
    monitor = DriftMonitor(reference, minimum_windows=100)
    windows = np.random.default_rng(0).choice(data.arrays["X_state"][train], (100, HISTORY))
    for window in windows[:-1]:
        monitor.observe(window)
    assert monitor.snapshot()["features"][0]["psi"] is None
    monitor.observe(windows[-1])
    assert not any(feature["alert"] for feature in monitor.snapshot()["features"])
    for _ in windows:
        monitor.observe(np.full((HISTORY, 11), 1e3))
    report = monitor.snapshot()
    assert report["windows"] == 200 and report["epoch_observations"] == 200 * HISTORY
    assert all(feature["alert"] for feature in report["features"])


@pytest.mark.serving_assets
def test_quality_gate_only_accepts_passing_validation_metrics():
    _, report, _ = validate_bundle(champion(REGISTRY))
    policy = read_json(POLICY)
    assert check_quality(report, policy)["passed"]
    with pytest.raises(ValueError, match="validation split"):
        check_quality({**report, "split": "test"}, policy)
    decision = check_quality(report, {**policy, "min_balanced_accuracy": 1.0})
    assert not decision["passed"] and not decision["checks"]["balanced_accuracy"]


@pytest.mark.serving_assets
def test_atomic_promotion_rollback_and_tamper_detection(tmp_path):
    source = champion(REGISTRY)
    registry = tmp_path / "registry"
    policy = read_json(POLICY)
    first = promote(registry, source, policy)
    second_run = shutil.copytree(source, tmp_path / "candidate")
    metadata = read_json(second_run / "metadata.json")
    second_id = "1" * 32 if metadata["run_id"] != "1" * 32 else "2" * 32
    write_json(second_run / "metadata.json", {**metadata, "run_id": second_id})
    with pytest.raises(ValueError, match="Promotion rejected"):
        promote(registry, second_run, {**policy, "min_subjects": 1000})
    assert champion(registry) == first
    second = promote(registry, second_run, policy)
    assert champion(registry) == second
    activate(registry, first.name)
    assert champion(registry) == first
    with (second / "drift_reference.json").open("ab") as file:
        file.write(b" ")
    with pytest.raises(ValueError, match="checksum"):
        activate(registry, second.name)
    assert champion(registry) == first
