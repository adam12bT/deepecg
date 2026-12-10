import numpy as np
import pytest

from deploy.training_space.datasets import append_recordings, load_upload


def archive(record_ids, subjects, splits, channel):
    count = len(record_ids)
    return {
        "record_id": np.asarray(record_ids),
        "record_subject_id": np.asarray(subjects),
        "record_split": np.asarray(splits),
        "channel": np.asarray(channel),
        "sampling_hz": np.asarray(100, dtype=np.int64),
        "X_state": np.zeros((count, 11), dtype=np.float32),
        "y_state": np.ones(count, dtype=np.int8),
        "state_record_id": np.asarray(record_ids),
        "state_subject_id": np.asarray(subjects),
        "state_split": np.asarray(splits),
        "state_epoch_end_sec": np.full(count, 30, dtype=np.int32),
        "X_forecast": np.zeros((count, 10, 11), dtype=np.float32),
        "y_forecast_min": np.full(count, 60, dtype=np.float32),
        "forecast_record_id": np.asarray(record_ids),
        "forecast_subject_id": np.asarray(subjects),
        "forecast_split": np.asarray(splits),
        "forecast_epoch_end_sec": np.full(count, 300, dtype=np.int32),
        "forecast_wake_onset_sec": np.full(count, -1, dtype=np.int32),
    }


def test_appending_mixed_source_recordings_preserves_provenance_and_forces_train():
    base = archive(["SC4001"], ["SC400"], ["train"], "EEG Fpz-Cz")
    incoming = archive(
        ["SC4001", "HMC-SN001"], ["SC400", "HMC-SN001"],
        ["train", "validation"], "mixed; see record_channel",
    )
    incoming.update({
        "record_source": np.asarray(["sleep-edf-sleep-cassette", "hmc-sleep-staging"]),
        "record_channel": np.asarray(["EEG Fpz-Cz", "EEG C4-M1"]),
        "record_native_sampling_hz": np.asarray([100, 256], dtype=np.int64),
    })

    merged, added = append_recordings(base, incoming)

    assert merged["channel"].item() == "mixed; see record_channel"
    assert merged["record_channel"].tolist() == ["EEG Fpz-Cz", "EEG C4-M1"]
    assert merged["record_source"].tolist() == ["sleep-edf-sleep-cassette", "hmc-sleep-staging"]
    assert merged["record_native_sampling_hz"].tolist() == [100, 256]
    assert merged["record_split"].tolist() == ["train", "train"]
    assert merged["state_split"].tolist() == ["train", "train"]
    assert added["recordings"] == 1


def test_appending_source_only_archive_keeps_base_records_and_metadata():
    base = archive(["SC4001"], ["SC400"], ["train"], "EEG Fpz-Cz")
    incoming = archive(["HMC-SN001"], ["HMC-SN001"], ["train"], "EEG C4-M1")
    incoming.update({
        "record_source": np.asarray(["hmc-sleep-staging"]),
        "record_channel": np.asarray(["EEG C4-M1"]),
        "record_native_sampling_hz": np.asarray([256], dtype=np.int64),
    })

    merged, _ = append_recordings(base, incoming)

    assert merged["record_id"].tolist() == ["SC4001", "HMC-SN001"]
    assert merged["record_source"].tolist() == ["sleep-edf-sleep-cassette", "hmc-sleep-staging"]
    assert merged["record_channel"].tolist() == ["EEG Fpz-Cz", "EEG C4-M1"]
    assert merged["channel"].item() == "mixed; see record_channel"


def test_appending_rejects_changes_to_existing_recording_provenance():
    base = archive(["SC4001"], ["SC400"], ["train"], "EEG Fpz-Cz")
    incoming = archive(
        ["SC4001", "HMC-SN001"], ["SC400", "HMC-SN001"],
        ["train", "train"], "mixed; see record_channel",
    )
    incoming.update({
        "record_source": np.asarray(["hmc-sleep-staging", "hmc-sleep-staging"]),
        "record_channel": np.asarray(["EEG C4-M1", "EEG C4-M1"]),
        "record_native_sampling_hz": np.asarray([256, 256], dtype=np.int64),
    })

    with pytest.raises(ValueError, match="changed existing recording provenance"):
        append_recordings(base, incoming)


def test_upload_requires_all_provenance_arrays_together(tmp_path):
    complete = tmp_path / "complete.npz"
    np.savez_compressed(
        complete,
        record_id=np.asarray(["HMC-SN001"]),
        record_source=np.asarray(["hmc-sleep-staging"]),
        record_channel=np.asarray(["EEG C4-M1"]),
        record_native_sampling_hz=np.asarray([256], dtype=np.int64),
    )
    assert "record_channel" in load_upload(complete, {"record_id"})

    partial = tmp_path / "partial.npz"
    np.savez_compressed(
        partial,
        record_id=np.asarray(["HMC-SN001"]),
        record_source=np.asarray(["hmc-sleep-staging"]),
    )
    with pytest.raises(ValueError, match="must be provided together"):
        load_upload(partial, {"record_id"})
