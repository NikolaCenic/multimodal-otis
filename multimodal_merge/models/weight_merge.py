import torch
import torch.nn as nn
from torch.func import functional_call

from multimodal_merge.models.base import make_classifier
from multimodal_merge.models.otis_loading import OTIS_DIMS, build_otis
from multimodal_merge.models.weight_merging_base import load_for_merging, mergeable_parameters


def _merge_group(param_name, granularity):
    """Name of the lambda group that an OTiS parameter belongs to."""
    if granularity == 'global':
        return 'all'
    if not param_name.startswith('blocks.'):
        return 'other'  # patch embedding, CLS / register tokens, final norm
    _, idx, layer = param_name.split('.')[:3]
    if granularity == 'block':
        return f'block{idx}'
    return f'block{idx}.attn' if layer in ('norm1', 'attn') else f'block{idx}.mlp'


class WeightMergeModel(nn.Module):
    """Merges the weights of N OTiS encoders into a single encoder, then one classifier.

    For every parameter: W = W_base + sum_i lambda_i * (W_i - W_base), with N = len(modality_paths).
    `granularity` selects which parameters share their N lambdas:
        'global'         one set for the whole encoder                                      (N lambdas)
        'block'          one set per transformer block + one for the rest                   ((depth + 1) * N)
        'block_attn_mlp' separate sets for attention (+ norm1) and MLP (+ norm2) per block,
                         + one for the rest                                                 ((2 * depth + 1) * N)
    The rest is the patch embedding, CLS / register tokens and the final norm.

    The base and the encoders stay frozen; only the lambdas (if learn_lambdas) and the classifier train.
    All encoders must have been fine-tuned from the same base weights, otherwise merging is not meaningful.
    They must also share pooling and attention sink settings; the base (and any None path) follows them.

    Args (others as in MultiOTiSBase):
        granularity: 'global' | 'block' | 'block_attn_mlp'.
        init_lambdas: initial lambdas, one per encoder in modality_paths order (or one number for all).
            None -> 1/N, i.e. the plain average of the encoders.
        learn_lambdas: False keeps the lambdas fixed at init_lambdas (e.g. for a grid search).
        base_path: checkpoint the encoders were fine-tuned from. None -> the OTiS pretrained weights.
    """

    GRANULARITIES = ('global', 'block', 'block_attn_mlp')

    def __init__(self, modality_paths, otis_size='base', num_tasks=1, freeze_encoders=True,
                 hidden_dim=None, dropout=0.0, granularity='global', init_lambdas=None,
                 learn_lambdas=True, base_path=None):
        super().__init__()
        if granularity not in self.GRANULARITIES:
            raise ValueError(f'Unknown granularity {granularity!r}, expected one of {self.GRANULARITIES}')
        if not freeze_encoders:
            raise ValueError('WeightMergeModel needs freeze_encoders=True. To fine-tune the merged encoder, '
                             'export it with merged_encoder().')
        self.modalities = list(modality_paths)
        self.num_tasks = num_tasks
        self.otis_size = otis_size
        self.granularity = granularity
        self.learn_lambdas = learn_lambdas
        self.feature_dim = OTIS_DIMS[otis_size]
        n = len(self.modalities)

        if init_lambdas is None:
            init_lambdas = 1.0 / n
        init = torch.as_tensor(init_lambdas, dtype=torch.float32)
        if init.ndim > 1 or (init.ndim == 1 and len(init) != n):
            raise ValueError(f'init_lambdas must be one number or {n} numbers (one per encoder).')

        self.backbone, encoders = load_for_merging(modality_paths, otis_size, base_path)
        self.otis_config = self.backbone.otis_config
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        base = mergeable_parameters(self.backbone)
        encoders = [mergeable_parameters(enc) for enc in encoders.values()]

        # Task vectors W_i - W_base, stacked over the encoders: (N, *param shape)
        self._delta_names = {k: 'delta__' + k.replace('.', '__') for k in base}
        for k, p in base.items():
            self.register_buffer(self._delta_names[k], torch.stack([e[k] - p for e in encoders]))

        param_groups = {k: _merge_group(k, granularity) for k in base}
        self.groups = list(dict.fromkeys(param_groups.values()))
        self._group_idx = {k: self.groups.index(g) for k, g in param_groups.items()}
        # (num groups, N)
        self.lambdas = nn.Parameter(init.expand(len(self.groups), n).clone(), requires_grad=learn_lambdas)

        self.classifier = make_classifier(self.feature_dim, num_tasks, hidden_dim, dropout)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # no dropout / drop-path in the frozen backbone
        return self

    def merged_parameters(self):
        """{OTiS parameter name: merged tensor}, differentiable w.r.t. the lambdas."""
        base = dict(self.backbone.named_parameters())
        return {k: base[k] + torch.tensordot(self.lambdas[self._group_idx[k]], getattr(self, name), dims=1)
                for k, name in self._delta_names.items()}

    def encode(self, ecg):
        """Pooled feature of the merged encoder (B, feature_dim)."""
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.learn_lambdas):
            return functional_call(self.backbone, self.merged_parameters(), (ecg.unsqueeze(1),))

    def forward(self, ecg):
        return self.classifier(self.encode(ecg))

    def lambda_dict(self):
        """{group: {modality: lambda}} for logging."""
        return {g: dict(zip(self.modalities, row)) for g, row in zip(self.groups, self.lambdas.tolist())}

    @torch.no_grad()
    def merged_encoder(self):
        """The merged encoder as a standalone, trainable OTiS backbone."""
        # Rebuilt instead of deepcopied: OTiS block forwards are closures over the original blocks.
        model = build_otis(self.otis_size, **self.otis_config).to(self.lambdas.device)
        model.load_state_dict({**self.backbone.state_dict(), **self.merged_parameters()})
        return model
