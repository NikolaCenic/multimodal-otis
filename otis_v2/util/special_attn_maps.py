# Copyright (c) Oezguen Turgut.
# All rights reserved.
"""
Online per-epoch visualisation of last-block special-token attention,
à la Figure 9 of "Vision Transformers Need Registers" (Darcet et al.).

A per-head plot is rendered for one synthetic sine_mod sample and one ECG
(lead 0) sample, for logging during pre-training.

The diagnostic is cheap: a single forward pass on two samples with manual
softmax restricted to the last block, gated on each attention module's
``collect_attn`` flag (no effect on the regular training path).
"""

import os

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")  # prevents tkinter error
import matplotlib.pyplot as plt

import wandb

from util.sine_patch_sim import SINE_MOD_DATA_PATH


_SAMPLE_CACHE = {}


def _load_sine_mod_sample(time_steps: int, sample_idx: int = 30):
    """Load a single ``sine_mod`` sample and return ``(1, 1, 1, T)``."""
    key = ("sine_mod", time_steps, sample_idx)
    if key in _SAMPLE_CACHE:
        return _SAMPLE_CACHE[key]

    if not os.path.exists(SINE_MOD_DATA_PATH):
        _SAMPLE_CACHE[key] = None
        return None

    data = torch.load(SINE_MOD_DATA_PATH, map_location="cpu", weights_only=False)
    _, s = data[sample_idx]
    s = s.float()[..., :time_steps]
    if s.shape[-1] < time_steps:
        s = torch.nn.functional.pad(s, (0, time_steps - s.shape[-1]))
    s = s.unsqueeze(0)                               # (1, 1, 1, T)
    _SAMPLE_CACHE[key] = s
    return s


def _load_domain_lead_sample(data_path: str, time_steps: int,
                             domain_name: str, occurrence_idx: int = 0,
                             lead_idx: int = 0):
    """Load lead ``lead_idx`` of the ``occurrence_idx``-th sample whose domain
    matches ``domain_name`` from a ``TimeSeriesDatasetMmap`` directory.

    If ``lead_idx`` exceeds the number of variates, the last available lead
    is used. Returns ``(1, 1, 1, T)`` or ``None`` on missing dir/domain.
    """
    if data_path is None:
        return None
    key = ("domain", os.path.realpath(data_path), time_steps,
           domain_name, occurrence_idx, lead_idx)
    if key in _SAMPLE_CACHE:
        return _SAMPLE_CACHE[key]

    paths = {n: os.path.join(data_path, n) for n in
             ("index.npy", "data.bin", "domains.npy", "domain_names.npy")}
    if not all(os.path.exists(p) for p in paths.values()):
        _SAMPLE_CACHE[key] = None
        return None

    names = [str(n) for n in
             np.load(paths["domain_names.npy"], allow_pickle=True).tolist()]
    if domain_name not in names:
        _SAMPLE_CACHE[key] = None
        return None
    domain_id = names.index(domain_name)
    domains = np.load(paths["domains.npy"])
    matches = np.where(domains == domain_id)[0]
    if matches.size == 0 or occurrence_idx >= matches.size:
        _SAMPLE_CACHE[key] = None
        return None
    sample_idx = int(matches[occurrence_idx])

    index = np.load(paths["index.npy"])
    o, d0, d1 = (int(index[sample_idx, 0]),
                 int(index[sample_idx, 1]),
                 int(index[sample_idx, 2]))
    fp = np.memmap(paths["data.bin"], dtype=np.float32, mode="r")
    arr = fp[o: o + d0 * d1].reshape(d0, d1).copy()  # (V, T)
    li = min(lead_idx, d0 - 1)
    s = torch.from_numpy(arr[li: li + 1])            # one lead → (1, T)
    if s.shape[-1] >= time_steps:
        s = s[..., :time_steps]
    else:
        s = torch.nn.functional.pad(s, (0, time_steps - s.shape[-1]))
    s = s.unsqueeze(0).unsqueeze(0)                  # (1, 1, 1, T)
    _SAMPLE_CACHE[key] = s
    return s


@torch.no_grad()
def _collect_special_attention(model, samples, attn_mask, device):
    """Diagnostic forward returning last-block softmax attention from special
    tokens to patches. Shape: ``(B, H, S, V, T)`` numpy array."""
    samples = samples.to(device, non_blocking=True)
    attn_mask = attn_mask.to(device, non_blocking=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        attn_special, _, _ = \
            model.forward_encoder_collect_last_attn(samples, attn_mask)
    return attn_special.float().cpu().numpy()


def _draw_attention_overlay(ax, signal, weights, patch_width, *, cmap, title):
    """Plot the signal in black and tint each patch column by attention."""
    n_patches = len(signal) // patch_width
    ax.plot(np.arange(len(signal)), signal,
            color="black", linewidth=0.6, alpha=0.8)
    vmax = float(weights.max()) if weights.size and weights.max() > 0 else 1.0
    norm = plt.Normalize(vmin=0.0, vmax=vmax)
    for i in range(n_patches):
        start = i * patch_width
        ax.axvspan(start, start + patch_width,
                   alpha=0.6, color=cmap(norm(weights[i])), linewidth=0)
    ax.set_xlim(0, len(signal))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=10)
    return norm


def _draw_signal_only(ax, signal, title=""):
    ax.plot(np.arange(len(signal)), signal, color="black", linewidth=0.8)
    ax.set_xlim(0, len(signal))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=10)


def _render_per_head_figure(signal, attn, patch_width, *, num_special):
    """Render a per-head Fig-9 figure for a single (sample, attention) pair.

    ``attn`` has shape ``(H, S, T)``; ``S = num_special = 1 + R``. The
    leftmost column shows the signal once, vertically centred across the
    ``H`` head rows; each head row tints the signal by the attention weights
    from CLS / register queries to patches.
    """
    H, S, _ = attn.shape
    n_cols = 1 + S
    sub = 2  # sub-rows per head, lets the signal sit centred when H is even
    plt.close("all")
    fig = plt.figure(figsize=(2.6 * n_cols, 1.6 * H))
    gs = fig.add_gridspec(H * sub, n_cols)

    sig_start = H - 1
    _draw_signal_only(fig.add_subplot(gs[sig_start:sig_start + sub, 0]),
                      signal, "")

    cmap = plt.cm.viridis
    last_norm = None
    for h in range(H):
        r_sub = h * sub
        for s_idx in range(num_special):
            tok = (r"$\mathtt{[CLS]}$" if s_idx == 0
                   else rf"$\mathtt{{[reg\ {s_idx - 1}]}}$")
            title = f"{tok} → patches" if h == 0 else ""
            ax = fig.add_subplot(gs[r_sub:r_sub + sub, 1 + s_idx])
            last_norm = _draw_attention_overlay(
                ax, signal, attn[h, s_idx], patch_width,
                cmap=cmap, title=title,
            )
    if last_norm is not None:
        cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=last_norm),
                            ax=fig.axes, shrink=0.6, pad=0.01)
        cbar.set_label("attention weight (per head)")
    return fig


@torch.no_grad()
def build_special_token_attention_figures(model, *,
                                          time_steps: int = 1008,
                                          patch_width: int = 24,
                                          ecg_data_path: str = None,
                                          sine_sample_idx: int = 30,
                                          ecg_occurrence_idx: int = 0,
                                          device=None):
    """Build one per-head Fig-9 figure per reference input (sine_mod + ECG
    lead 0). Returns a list of ``(label, Figure)`` (empty if no input loads).

    The caller is responsible for closing the returned figures. The model is
    temporarily switched to eval mode and restored afterwards.
    """
    underlying = model.module if hasattr(model, "module") else model
    if device is None:
        device = next(underlying.parameters()).device

    inputs = []
    sine = _load_sine_mod_sample(time_steps, sample_idx=sine_sample_idx)
    if sine is not None:
        inputs.append(("sine_mod", sine))
    ecg = _load_domain_lead_sample(ecg_data_path, time_steps,
                                   domain_name="ecg",
                                   occurrence_idx=ecg_occurrence_idx,
                                   lead_idx=11)
    if ecg is not None:
        inputs.append(("ecg", ecg))
    if not inputs:
        return []

    samples = torch.cat([s for _, s in inputs], dim=0)
    n_patches_t = time_steps // patch_width
    attn_mask = torch.ones(samples.shape[0], 1, n_patches_t)

    R = getattr(underlying, "num_register_tokens", 0)
    S = 1 + R

    was_training = underlying.training
    underlying.eval()
    try:
        attn = _collect_special_attention(underlying, samples, attn_mask, device)
    finally:
        if was_training:
            underlying.train()

    attn = attn[:, :, :, 0, :]  # (B, H, S, V=1, T) → (B, H, S, T)

    figures = []
    for b, (label, sample) in enumerate(inputs):
        signal = sample[0, 0, 0].numpy()
        fig = _render_per_head_figure(signal, attn[b], patch_width,
                                      num_special=S)
        figures.append((label, fig))
    return figures


def plot_special_token_attention(model, **kwargs):
    """Wandb-friendly wrapper around
    :func:`build_special_token_attention_figures`. Returns a dict mapping
    ``label`` → ``wandb.Image`` (empty dict if no inputs were available)."""
    figures = build_special_token_attention_figures(model, **kwargs)
    images = {}
    for label, fig in figures:
        images[label] = wandb.Image(fig)
        plt.close(fig)
    return images
