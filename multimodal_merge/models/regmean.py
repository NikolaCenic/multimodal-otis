import torch
import torch.nn as nn

from multimodal_merge.models.weight_merging_base import StaticMergeModel, load_for_merging, mergeable_parameters


def linear_layers(model):
    """{name: module} of the layers that RegMean solves for. The patch embedding is linear in each patch."""
    layers = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    conv = model.patch_embed.proj
    if conv.stride != conv.kernel_size or any(conv.padding) or conv.groups != 1:
        raise ValueError('RegMean expects non-overlapping, unpadded patches.')
    return {'patch_embed.proj': conv, **layers}


@torch.no_grad()
def compute_grams(model, ecg_batches, device):
    """{layer name: X^T X / number of inputs X}, over all tokens of all ECGs. ecg_batches yields (B, 12, 5000)."""
    grams, counts, handles = {}, {}, []

    def make_hook(name):
        def hook(module, args):
            x = args[0].float()
            if isinstance(module, nn.Conv2d):  # (B, C, H, W) -> one row per patch
                x = nn.functional.unfold(x, module.kernel_size, stride=module.stride).transpose(1, 2)
            x = x.flatten(0, -2)
            gram = (x.T @ x).double()
            grams[name] = grams[name] + gram if name in grams else gram
            counts[name] = counts.get(name, 0) + len(x)
        return hook

    layers = linear_layers(model)
    original_device = next(model.parameters()).device
    model.to(device).eval()
    try:
        handles = [layer.register_forward_pre_hook(make_hook(name)) for name, layer in layers.items()]
        for ecg in ecg_batches:
            model(ecg.to(device).unsqueeze(1))
    finally:
        for h in handles:
            h.remove()
        model.to(original_device)
    if set(grams) != set(layers):
        raise RuntimeError(f'No inputs recorded for {sorted(set(layers) - set(grams))}: no ECGs, or unused layers.')
    return {name: (g / counts[name]).cpu() for name, g in grams.items()}


def regmean(encoders, grams, alpha=0.9):
    """RegMean (Jin et al., 2023), following the authors' code.

    Linear weights: the matrix whose outputs are closest, in the least-squares sense, to those of every encoder on
    its own inputs, W = (sum_i G_i)^-1 sum_i G_i W_i (W as inputs x outputs). All other parameters, including
    biases, are averaged.

    grams: one compute_grams() result per encoder. alpha: factor on the off-diagonal entries of G_i; smaller is
    more regularised, 1 = none.
    """
    if not 0 <= alpha <= 1:
        raise ValueError(f'alpha must be in [0, 1], got {alpha}')
    merged = {k: torch.stack([e[k] for e in encoders]).mean(0) for k in encoders[0]}
    for name in grams[0]:
        key = f'{name}.weight'
        mean = merged[key].double().flatten(1).T  # (inputs, outputs)
        G = torch.stack([g[name] for g in grams]).double()
        G = alpha * G + (1 - alpha) * torch.diag_embed(G.diagonal(dim1=1, dim2=2))
        # Solved as a correction to the mean: the same solution, but inputs that never vary from 0 keep the mean
        rhs = sum(g @ (e[key].double().flatten(1).T - mean) for g, e in zip(G, encoders))
        total = G.sum(0)
        total.diagonal().add_(1e-10 * total.diagonal().mean())
        merged[key] = (mean + torch.linalg.solve(total, rhs)).T.reshape(merged[key].shape).to(merged[key].dtype)
    return merged


class RegMeanModel(StaticMergeModel):
    """RegMean: every linear layer becomes the least-squares fit to all encoders' outputs on their own ECGs.

    Args (others as in MultiOTiSBase):
        ecg_batches: {modality: iterable of ECG batches (B, 12, 5000)}, unlabelled ECGs per encoder, ideally from
            its own training data. Used once, to compute the input Gram matrices.
        alpha: factor on the off-diagonal entries of the Gram matrices; 1 = no regularisation.
        device: where to run the encoders for the Gram matrices. None -> GPU if available.
    """

    def __init__(self, modality_paths, ecg_batches, otis_size='base', num_tasks=1, freeze_encoders=True,
                 hidden_dim=None, dropout=0.0, alpha=0.9, device=None):
        super().__init__(modality_paths, otis_size, num_tasks, freeze_encoders, hidden_dim, dropout)
        if set(ecg_batches) != set(modality_paths):
            raise ValueError(f'ecg_batches needs one entry per encoder {self.modalities}, got {list(ecg_batches)}')
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        base, encoders = load_for_merging(modality_paths, otis_size)  # base: only the container of the merged weights
        grams = [compute_grams(enc, ecg_batches[m], device) for m, enc in encoders.items()]
        self._set_merged(base, regmean([mergeable_parameters(e) for e in encoders.values()], grams, alpha))
