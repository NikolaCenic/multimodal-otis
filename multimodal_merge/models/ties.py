import torch

from multimodal_merge.models.weight_merging_base import StaticMergeModel, load_for_merging, mergeable_parameters


def ties(base, encoders, density=0.2, scale=1.0):
    """TIES-Merging (Yadav et al., 2023), following the authors' code (majority sign, disjoint mean).

    1. Trim: per encoder keep the `density` fraction of W_i - W_base with the largest magnitude, over all
       parameters together. 2. Elect: per weight, the sign of the sum of the trimmed changes; where that sum is
       zero, the overall majority sign. 3. Merge: average only the kept changes that have the elected sign.
    """
    if not 0 < density <= 1:
        raise ValueError(f'density must be in (0, 1], got {density}')
    names = list(base)
    deltas = torch.stack([torch.cat([(e[k] - base[k]).flatten() for k in names]) for e in encoders])  # (N, P)

    drop = deltas.shape[1] - int(deltas.shape[1] * density)
    if drop > 0:
        # Unlike `>= kth value` in the authors' code, encoders with many equal (e.g. zero) changes keep no extra ones
        threshold = deltas.abs().kthvalue(drop, dim=1, keepdim=True).values
        deltas = deltas * (deltas.abs() > threshold)

    signs = deltas.sum(0).sign()
    signs[signs == 0] = signs.sum().sign()
    keep = deltas * signs > 0
    merged = (deltas * keep).sum(0) / keep.sum(0).clamp(min=1)

    chunks = merged.split([base[k].numel() for k in names])
    return {k: base[k] + scale * d.view_as(base[k]) for k, d in zip(names, chunks)}


class TIESModel(StaticMergeModel):
    """TIES-Merging: keep each encoder's largest weight changes, resolve sign conflicts, average what agrees.

    Args (others as in MultiOTiSBase):
        density: fraction of each encoder's weight changes to keep.
        scale: factor on the merged change.
        base_path: checkpoint the encoders were fine-tuned from. None -> the OTiS pretrained weights.
    """

    def __init__(self, modality_paths, otis_size='base', num_tasks=1, freeze_encoders=True,
                 hidden_dim=None, dropout=0.0, density=0.2, scale=1.0, base_path=None):
        super().__init__(modality_paths, otis_size, num_tasks, freeze_encoders, hidden_dim, dropout)
        base, encoders = load_for_merging(modality_paths, otis_size, base_path)
        self._set_merged(base, ties(mergeable_parameters(base),
                                    [mergeable_parameters(e) for e in encoders.values()], density, scale))
