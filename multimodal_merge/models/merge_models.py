"""Three ways to combine several OTiS ECG encoders (e.g. pretrained with CLIP on different modalities).

All models take `modality_paths`, a dict {name: checkpoint path or None}, with any number of entries.
Each path is loaded as one OTiS ECG encoder (None -> the plain OTiS pretrained weights), and every
model maps an ECG (B, 12, 5000) to task logits (B, num_tasks).

- PredictionMeanModel: one classifier per encoder; the per-encoder logits are averaged per instance.
- FeatureMeanModel:    the encoders' pooled features are averaged, then one shared classifier.
- FeatureConcatModel:  the encoders' pooled features are concatenated, then one classifier.
- SingleEncoderModel:  baseline: only the encoder selected by the `modality` key, then one classifier.

The merged feature is the pooled OTiS embedding the encoders were trained with (mean over patch tokens
+ fc_norm, global_pool=True); the CLS token is unused in all our encoders.
"""
import torch
import torch.nn as nn

from multimodal_merge.models.otis_loading import OTiSFeatureExtractor


def make_classifier(in_dim, num_tasks, hidden_dim=None, dropout=0.0):
    """Linear classifier, or a one-hidden-layer MLP if hidden_dim is given."""
    if hidden_dim is None:
        return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, num_tasks))
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, num_tasks),
    )


class MultiOTiSBase(nn.Module):
    """Loads one OTiS encoder per entry of modality_paths.

    Args:
        modality_paths: {modality name: checkpoint path or None}. Names must not contain '.'.
        otis_size: 'base' | 'small' | 'large' | 'huge' (all encoders must have this size).
        num_tasks: number of output logits (classes for multi-class, labels for multi-label, targets
            for regression). The loss / activation is up to the training code.
        freeze_encoders: freeze the OTiS encoders (only the classifier(s) train). Frozen encoders are
            kept in eval mode.
        hidden_dim: None for linear classifier(s), else the hidden width of an MLP classifier.
        dropout: dropout before the (last) linear layer.
    """

    def __init__(self, modality_paths, otis_size='base', num_tasks=1, freeze_encoders=True,
                 hidden_dim=None, dropout=0.0):
        super().__init__()
        if not modality_paths:
            raise ValueError('modality_paths must contain at least one modality.')
        bad = [m for m in modality_paths if '.' in m or not m]
        if bad:
            raise ValueError(f'Invalid modality names {bad}: must be non-empty and contain no ".".')
        self.modalities = list(modality_paths)
        self.num_tasks = num_tasks
        self.encoders = nn.ModuleDict({
            m: OTiSFeatureExtractor(path, size=otis_size, freeze=freeze_encoders)
            for m, path in modality_paths.items()
        })
        self.feature_dim = next(iter(self.encoders.values())).out_dim
        for m, path in modality_paths.items():
            print(f'[{type(self).__name__}] {m}: OTiS-{otis_size} from {path or "pretrained OTiS weights"}')

    def encode(self, ecg):
        """{modality: pooled feature (B, feature_dim)}."""
        return {m: enc(ecg) for m, enc in self.encoders.items()}


class PredictionMeanModel(MultiOTiSBase):
    """Late fusion: a separate classifier per encoder, logits averaged per instance."""

    def __init__(self, modality_paths, otis_size='base', num_tasks=1, freeze_encoders=True,
                 hidden_dim=None, dropout=0.0):
        super().__init__(modality_paths, otis_size, num_tasks, freeze_encoders, hidden_dim, dropout)
        self.classifiers = nn.ModuleDict({
            m: make_classifier(self.feature_dim, num_tasks, hidden_dim, dropout) for m in self.modalities
        })

    def forward_per_modality(self, ecg):
        """{modality: logits (B, num_tasks)} before merging."""
        return {m: self.classifiers[m](f) for m, f in self.encode(ecg).items()}

    def forward(self, ecg):
        logits = self.forward_per_modality(ecg)
        return torch.stack(list(logits.values()), dim=0).mean(dim=0)


class FeatureMeanModel(MultiOTiSBase):
    """Feature-level fusion by averaging the pooled features, then one shared classifier.

    Averaging assumes the encoders' feature spaces are compatible, which is plausible when they were all
    fine-tuned from the same OTiS initialization.
    """

    def __init__(self, modality_paths, otis_size='base', num_tasks=1, freeze_encoders=True,
                 hidden_dim=None, dropout=0.0):
        super().__init__(modality_paths, otis_size, num_tasks, freeze_encoders, hidden_dim, dropout)
        self.classifier = make_classifier(self.feature_dim, num_tasks, hidden_dim, dropout)

    def forward(self, ecg):
        features = torch.stack(list(self.encode(ecg).values()), dim=0).mean(dim=0)
        return self.classifier(features)


class FeatureConcatModel(MultiOTiSBase):
    """Feature-level fusion by concatenating the pooled features (in modality_paths order), then one classifier."""

    def __init__(self, modality_paths, otis_size='base', num_tasks=1, freeze_encoders=True,
                 hidden_dim=None, dropout=0.0):
        super().__init__(modality_paths, otis_size, num_tasks, freeze_encoders, hidden_dim, dropout)
        self.classifier = make_classifier(self.feature_dim * len(self.modalities), num_tasks, hidden_dim, dropout)

    def forward(self, ecg):
        features = torch.cat(list(self.encode(ecg).values()), dim=-1)
        return self.classifier(features)


class SingleEncoderModel(MultiOTiSBase):
    """Baseline: only the encoder of one modality, selected by `modality`, plus one classifier.

    Takes the same modality_paths dict as the fusion models (so configs can be shared), but loads only
    modality_paths[modality]; the other entries are ignored and never loaded.
    """

    def __init__(self, modality_paths, modality, otis_size='base', num_tasks=1, freeze_encoders=True,
                 hidden_dim=None, dropout=0.0):
        if modality not in modality_paths:
            raise ValueError(f'Unknown modality {modality!r}, expected one of {list(modality_paths)}')
        super().__init__({modality: modality_paths[modality]}, otis_size, num_tasks, freeze_encoders,
                         hidden_dim, dropout)
        self.modality = modality
        self.classifier = make_classifier(self.feature_dim, num_tasks, hidden_dim, dropout)

    def forward(self, ecg):
        return self.classifier(self.encoders[self.modality](ecg))


MERGE_MODELS = {
    'prediction_mean': PredictionMeanModel,
    'feature_mean': FeatureMeanModel,
    'feature_concat': FeatureConcatModel,
    'single': SingleEncoderModel,
}
