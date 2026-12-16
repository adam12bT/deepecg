"""PyTorch backbone, task heads, and checkpoint inference for the EEG pipeline."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from eeg_data import CLASS_LABELS, FEATURE_NAMES, HISTORY, N_CLASSES, N_FEATURES, N_STAGES, STAGE_NAMES, normalize


FORECAST_FEATURES = N_FEATURES + N_STAGES


class CausalEncoderLayer(nn.Module):
    def __init__(self, width=64, heads=4, feedforward=128, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.dropout = dropout
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, feedforward), nn.GELU(), nn.Dropout(dropout), nn.Linear(feedforward, width),
        )
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, steps, width = x.shape
        qkv = self.qkv(self.attn_norm(x)).reshape(batch, steps, 3, self.heads, self.head_width)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0,
        )
        attention = attention.transpose(1, 2).reshape(batch, steps, width)
        x = x + self.residual_dropout(self.attn_out(attention))
        return x + self.residual_dropout(self.ff(self.ff_norm(x)))


class CausalEncoder(nn.Module):
    """Causal convolution and Transformer over at most HISTORY epochs."""

    def __init__(self, features, dropout=0.1):
        super().__init__()
        width = 64
        kernel = 3
        self.features = features
        self.left_padding = kernel - 1
        self.conv = nn.Conv1d(features, width, kernel_size=kernel)
        self.position = nn.Embedding(HISTORY, width)
        self.encoder = nn.Sequential(*(CausalEncoderLayer(dropout=dropout) for _ in range(2)))
        self.final_norm = nn.LayerNorm(width)

    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.features or not 1 <= x.shape[1] <= HISTORY:
            raise ValueError(f"Expected (batch, 1 to {HISTORY}, {self.features}) features.")
        x = F.pad(x.transpose(1, 2), (self.left_padding, 0))
        x = F.gelu(self.conv(x)).transpose(1, 2)
        x = x + self.position(torch.arange(x.shape[1], device=x.device))
        return self.final_norm(self.encoder(x))


class SleepStageClassifier(nn.Module):
    """Predict a stage for every epoch from that epoch and the ones before it."""

    def __init__(self, dropout=0.1):
        super().__init__()
        self.backbone = CausalEncoder(N_FEATURES, dropout)
        self.stage_head = nn.Linear(64, N_STAGES)

    def forward(self, x):
        return self.stage_head(self.backbone(x))


class AwakeningForecaster(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.backbone = CausalEncoder(FORECAST_FEATURES, dropout)
        self.forecast_head = nn.Linear(64, N_CLASSES)

    def forward(self, x, last=None):
        """Forecast from the final epoch, or from position `last` when shorter histories are padded."""
        encoded = self.backbone(x)
        if last is None:
            return self.forecast_head(encoded[:, -1])
        return self.forecast_head(encoded[torch.arange(len(x), device=x.device), last])


class SleepStageForecastPipeline(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.stage_classifier = SleepStageClassifier(dropout)
        self.forecaster = AwakeningForecaster(dropout)

    def forward(self, x, stage_probabilities=None, last=None):
        stage_logits = self.stage_classifier(x)
        if stage_probabilities is None:
            stage_probabilities = stage_logits.softmax(dim=-1)
        if stage_probabilities.shape != (*x.shape[:2], N_STAGES):
            raise ValueError(f"Stage probabilities must have shape (batch, time, {N_STAGES}).")
        forecast_logits = self.forecaster(torch.cat((x, stage_probabilities), dim=-1), last)
        return stage_logits, forecast_logits


@torch.inference_mode()
def verify_causality(model, x):
    """Perturb each possible suffix and compare untouched prefix predictions."""
    was_training = model.training
    model.eval()
    try:
        state, forecast = model(x)
        assert state.shape == (len(x), HISTORY, N_STAGES)
        assert forecast.shape == (len(x), N_CLASSES)
        max_change = 0.0
        for cut in range(1, HISTORY):
            modified = x.clone()
            modified[:, cut:] = -7.0 * x[:, cut:] + 3.0
            changed, _ = model(modified)
            torch.testing.assert_close(state[:, :cut], changed[:, :cut], rtol=1e-5, atol=1e-5)
            max_change = max(max_change, (state[:, :cut] - changed[:, :cut]).abs().max().item())
            prefix_state, prefix_forecast = model(x[:, :cut])
            torch.testing.assert_close(state[:, :cut], prefix_state, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(model.forecaster(torch.cat((x[:, :cut],
                                           state[:, :cut].softmax(dim=-1)), dim=-1)),
                                       prefix_forecast, rtol=1e-5, atol=1e-5)
        return max_change
    finally:
        model.train(was_training)


def load_checkpoint(path: str | Path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["version"] != 4 or tuple(payload["feature_names"]) != FEATURE_NAMES:
        raise ValueError("Unsupported checkpoint version or feature order.")
    mean = payload["feature_mean"].numpy()
    scale = payload["feature_scale"].numpy()
    if (mean.shape != (N_FEATURES,) or scale.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError("Invalid checkpoint normalization statistics.")
    if tuple(payload.get("stage_names", ())) != STAGE_NAMES:
        raise ValueError("Unsupported sleep-stage class order.")
    if payload["history_epochs"] != HISTORY or tuple(payload["forecast_classes"]) != CLASS_LABELS:
        raise ValueError("Unsupported history length or forecast outcomes.")
    model = SleepStageForecastPipeline(dropout=payload["dropout"]).to(device)
    model.load_state_dict(payload["model_state"])
    return model.eval(), mean, scale, payload


@torch.inference_mode()
def predict_with_stages(model, mean, scale, window):
    raw = np.asarray(window, dtype=np.float32)
    if raw.shape != (HISTORY, N_FEATURES) or not np.isfinite(raw).all():
        raise ValueError(f"Provide a finite {HISTORY} × {N_FEATURES} raw feature matrix.")
    with np.errstate(over="ignore", invalid="ignore"):
        normalized = normalize(raw, mean, scale)
    if not np.isfinite(normalized).all():
        raise ValueError("Feature values are outside the supported numeric range.")
    x = torch.as_tensor(normalized[None], device=next(model.parameters()).device)
    stage_logits, forecast_logits = model(x)
    stage_probs = stage_logits[0].softmax(dim=-1)
    return ((1 - stage_probs[:, 0]).cpu().numpy(),
            forecast_logits[0].softmax(dim=-1).cpu().numpy(),
            stage_probs.cpu().numpy())
