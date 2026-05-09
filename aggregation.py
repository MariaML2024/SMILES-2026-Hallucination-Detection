"""
aggregation.py - self-contained hidden-state feature extraction.

The extractor keeps a small ladder of last-token representations for
train-fold supervised projections in ``probe.py`` and appends independent
window/statistical features.  It intentionally avoids copied feature groups
such as graph Laplacians, fixed SHAP-selected lists, or CatBoost-specific
inputs from public forks.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

REPRESENTATION_LAYERS: list[int] = [8, 10, 12, 14, 16, 18, 20, 22, 24]
HIDDEN_DIM: int = 896
WINDOW_LAYERS: list[int] = [10, 14, 18, 22, 24]


def _safe_std(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return x.float().std(dim=dim, unbiased=False)


def _entropy_from_logits(x: torch.Tensor) -> torch.Tensor:
    p = torch.softmax(x.float(), dim=-1)
    return -(p * torch.log(p + 1e-10)).sum(dim=-1)


def _energy_entropy(x: torch.Tensor) -> torch.Tensor:
    e = x.float().pow(2)
    p = e / (e.sum(dim=-1, keepdim=True) + 1e-10)
    return -(p * torch.log(p + 1e-10)).sum(dim=-1)


def _kurtosis(x: torch.Tensor) -> torch.Tensor:
    z = (x.float() - x.float().mean(dim=-1, keepdim=True)) / (
        _safe_std(x, dim=-1).unsqueeze(-1) + 1e-10
    )
    return z.pow(4).mean(dim=-1) - 3.0


def _quantiles(x: torch.Tensor, qs: list[float]) -> torch.Tensor:
    return torch.quantile(x.float(), torch.tensor(qs, device=x.device), dim=0)


def _last_token_feature_names() -> list[str]:
    stats = [
        "norm",
        "mean",
        "std",
        "absmean",
        "q10",
        "q50",
        "q90",
        "softmax_entropy",
        "energy_entropy",
        "kurtosis",
    ]
    return [f"last_L{layer}_{name}" for layer in REPRESENTATION_LAYERS for name in stats]


def _transition_feature_names() -> list[str]:
    names: list[str] = []
    for prev_layer, next_layer in zip(REPRESENTATION_LAYERS, REPRESENTATION_LAYERS[1:]):
        names.extend(
            [
                f"ladder_cos_{prev_layer}_{next_layer}",
                f"ladder_delta_norm_{prev_layer}_{next_layer}",
                f"ladder_delta_mean_abs_{prev_layer}_{next_layer}",
            ]
        )
    return names


def _window_feature_names() -> list[str]:
    stats = [
        "norm_mean",
        "norm_std",
        "norm_max",
        "norm_slope",
        "entropy_mean",
        "entropy_max",
        "entropy_std",
        "energy_entropy_mean",
        "kurtosis_max",
        "cos_to_last_mean",
        "cos_to_last_min",
        "cos_to_last_std",
    ]
    return [f"tail_L{layer}_{name}" for layer in WINDOW_LAYERS for name in stats]


def engineered_feature_names() -> list[str]:
    names = ["seq_len", "tail_len"]
    names.extend(_last_token_feature_names())
    names.extend(_transition_feature_names())
    names.extend(_window_feature_names())
    return names


def aggregate(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Flatten selected last-token embeddings and append engineered features."""
    if hidden_states.device.type == "mps":
        hidden_states = hidden_states.cpu()
        attention_mask = attention_mask.cpu()

    real_positions = attention_mask.nonzero(as_tuple=False).flatten()
    last_pos = int(real_positions[-1].item())
    embeddings = hidden_states[REPRESENTATION_LAYERS, last_pos, :].float().flatten()
    engineered = extract_geometric_features(hidden_states, attention_mask)
    return torch.cat([embeddings, engineered], dim=0)


def _last_token_stats(hidden_states: torch.Tensor, last_pos: int) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    for layer in REPRESENTATION_LAYERS:
        x = hidden_states[layer, last_pos, :].float()
        qs = _quantiles(x, [0.10, 0.50, 0.90])
        parts.extend(
            [
                x.norm().unsqueeze(0),
                x.mean().unsqueeze(0),
                _safe_std(x).unsqueeze(0),
                x.abs().mean().unsqueeze(0),
                qs[0:1],
                qs[1:2],
                qs[2:3],
                _entropy_from_logits(x).unsqueeze(0),
                _energy_entropy(x).unsqueeze(0),
                _kurtosis(x).unsqueeze(0),
            ]
        )
    return torch.cat(parts)


def _transition_stats(hidden_states: torch.Tensor, last_pos: int) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    for prev_layer, next_layer in zip(REPRESENTATION_LAYERS, REPRESENTATION_LAYERS[1:]):
        a = hidden_states[prev_layer, last_pos, :].float()
        b = hidden_states[next_layer, last_pos, :].float()
        delta = b - a
        parts.extend(
            [
                F.cosine_similarity(a, b, dim=0).unsqueeze(0),
                delta.norm().unsqueeze(0),
                delta.abs().mean().unsqueeze(0),
            ]
        )
    return torch.cat(parts)


def _tail_window_stats(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    last_pos: int,
) -> torch.Tensor:
    real_positions = attention_mask.nonzero(as_tuple=False).flatten()
    tail_len = max(4, min(96, int(real_positions.numel()) // 3))
    tail_positions = real_positions[-tail_len:]
    parts: list[torch.Tensor] = []

    for layer in WINDOW_LAYERS:
        tail = hidden_states[layer, tail_positions, :].float()
        last = hidden_states[layer, last_pos, :].float().unsqueeze(0)

        norms = tail.norm(dim=-1)
        ent = _entropy_from_logits(tail)
        energy_ent = _energy_entropy(tail)
        kurt = _kurtosis(tail)
        cos = F.cosine_similarity(tail, last.expand_as(tail), dim=-1)
        idx = torch.arange(len(norms), device=norms.device).float()
        idx = (idx - idx.mean()) / (_safe_std(idx) + 1e-10)
        slope = ((norms - norms.mean()) * idx).mean()

        parts.extend(
            [
                norms.mean().unsqueeze(0),
                _safe_std(norms).unsqueeze(0),
                norms.max().unsqueeze(0),
                slope.unsqueeze(0),
                ent.mean().unsqueeze(0),
                ent.max().unsqueeze(0),
                _safe_std(ent).unsqueeze(0),
                energy_ent.mean().unsqueeze(0),
                kurt.max().unsqueeze(0),
                cos.mean().unsqueeze(0),
                cos.min().unsqueeze(0),
                _safe_std(cos).unsqueeze(0),
            ]
        )
    return torch.cat(parts)


def extract_geometric_features(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Return fixed-length statistical features for one sample."""
    if hidden_states.device.type == "mps":
        hidden_states = hidden_states.cpu()
        attention_mask = attention_mask.cpu()

    real_positions = attention_mask.nonzero(as_tuple=False).flatten()
    last_pos = int(real_positions[-1].item())
    device = hidden_states.device
    seq_len = torch.tensor([float(real_positions.numel())], device=device)
    tail_len = torch.tensor(
        [float(max(4, min(96, int(real_positions.numel()) // 3)))],
        device=device,
    )

    return torch.cat(
        [
            seq_len,
            tail_len,
            _last_token_stats(hidden_states, last_pos),
            _transition_stats(hidden_states, last_pos),
            _tail_window_stats(hidden_states, attention_mask, last_pos),
        ]
    )


def aggregation_and_feature_extraction(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    use_geometric: bool = False,
) -> torch.Tensor:
    """Entry point used by ``solution.py``.

    The engineered block is always included because the probe relies on a
    stable layout.  ``use_geometric`` remains only for compatibility with the
    original template.
    """
    _ = use_geometric
    return aggregate(hidden_states, attention_mask)
