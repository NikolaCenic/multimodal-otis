"""Shared by the weight-merging models: loading encoders that can be merged, and the base of the label-free methods.

The merging functions take and return {parameter name: tensor} dicts, one per encoder, with identical names and shapes.
"""
import torch
import torch.nn as nn

from multimodal_merge.models.base import make_classifier
from multimodal_merge.models.otis_loading import OTIS_DIMS, build_otis, load_otis


def load_for_merging(modality_paths, otis_size='base', base_path=None):
    """(base encoder, {modality: encoder}), all with the same pooling and attention sink settings.

    The settings come from the checkpoints and must agree; the base and any None path follow them.
    """
    if not modality_paths:
        raise ValueError('modality_paths must contain at least one modality.')
    encoders = {m: load_otis(path, otis_size) if path else None for m, path in modality_paths.items()}
    configs = {m: enc.otis_config for m, enc in encoders.items() if enc is not None}
    config = next(iter(configs.values()), None)
    if any(c != config for c in configs.values()):
        raise ValueError(f'Cannot merge weights of encoders with different settings: {configs}')
    base = load_otis(base_path, otis_size, config=config)
    for m, path in modality_paths.items():
        if encoders[m] is None:
            encoders[m] = load_otis(None, otis_size, config=base.otis_config)
        print(f'[weight merging] {m}: OTiS-{otis_size} from {path or "pretrained OTiS weights"} {base.otis_config}')
    return base, encoders


def mergeable_parameters(model):
    """{name: tensor} of the parameters to merge: all but pos_embed, which OTiS does not use."""
    return {k: p.detach() for k, p in model.named_parameters() if k != 'pos_embed'}


class StaticMergeModel(nn.Module):
    """Base of the methods that merge the encoders once, without task labels, into one frozen encoder.

    Only the classifier trains. Subclasses pass the merged {parameter name: tensor} to _set_merged. As in
    WeightMergeModel, the encoders must come from the same base weights and share their settings.
    """

    def __init__(self, modality_paths, otis_size='base', num_tasks=1, freeze_encoders=True,
                 hidden_dim=None, dropout=0.0):
        super().__init__()
        if not freeze_encoders:
            raise ValueError(f'{type(self).__name__} needs freeze_encoders=True. To fine-tune the merged encoder, '
                             'export it with merged_encoder().')
        self.modalities = list(modality_paths)
        self.num_tasks = num_tasks
        self.otis_size = otis_size
        self.feature_dim = OTIS_DIMS[otis_size]
        self.classifier = make_classifier(self.feature_dim, num_tasks, hidden_dim, dropout)

    def _set_merged(self, backbone, merged):
        backbone.load_state_dict({**backbone.state_dict(), **merged})
        self.otis_config = backbone.otis_config
        self.backbone = backbone.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # no dropout / drop-path in the frozen backbone
        return self

    def encode(self, ecg):
        """Pooled feature of the merged encoder (B, feature_dim)."""
        with torch.no_grad():
            return self.backbone(ecg.unsqueeze(1))

    def forward(self, ecg):
        return self.classifier(self.encode(ecg))

    @torch.no_grad()
    def merged_encoder(self):
        """A trainable copy of the merged encoder as a standalone OTiS backbone."""
        model = build_otis(self.otis_size, **self.otis_config).to(next(self.backbone.parameters()).device)
        model.load_state_dict(self.backbone.state_dict())
        return model
