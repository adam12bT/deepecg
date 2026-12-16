import numpy as np
import torch

from eeg_data import HISTORY, outcome_classes
from eeg_model import SleepStageForecastPipeline, predict_with_stages, verify_causality


def test_model_shapes_probabilities_and_causality_without_private_assets():
    torch.manual_seed(495)
    model = SleepStageForecastPipeline().eval()
    window = np.random.default_rng(495).normal(size=(HISTORY, 11)).astype(np.float32)
    mean = np.zeros(11, dtype=np.float32)
    scale = np.ones(11, dtype=np.float32)
    asleep, forecast, stages = predict_with_stages(model, mean, scale, window)
    assert asleep.shape == (HISTORY,) and np.all((asleep >= 0) & (asleep <= 1))
    assert forecast.shape == (4,)
    np.testing.assert_allclose(forecast.sum(), 1.0, atol=1e-6)
    assert stages.shape == (HISTORY, 5)
    assert verify_causality(model, torch.from_numpy(window[None])) < 1e-5


def test_padded_short_history_matches_the_unpadded_forecast():
    torch.manual_seed(495)
    model = SleepStageForecastPipeline().eval()
    short = torch.randn(1, 7, 11)
    padded = torch.zeros(1, HISTORY, 11)
    padded[:, :7] = short
    with torch.inference_mode():
        torch.testing.assert_close(model(short)[1], model(padded, last=torch.tensor([6]))[1], rtol=1e-5, atol=1e-5)


def test_five_minute_bins_map_to_the_four_forecast_outcomes():
    assert outcome_classes(np.arange(13)).tolist() == [0] * 3 + [1] * 3 + [2] * 6 + [3]
