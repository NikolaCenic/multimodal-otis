"""Shared by the merge models: the classifier head and the loading of one OTiS encoder per modality."""
import torch.nn as nn

from multimodal_merge.models.otis_loading import OTiSFeatureExtractor


def make_classifier(in_dim, num_tasks, hidden_dim=None, dropout=0.0):
    """Linear classifier if hidden_dim is None, else an MLP: an int for one hidden layer, a list for several."""
    if hidden_dim is None:
        return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, num_tasks))
    layers = []
    for width in [hidden_dim] if isinstance(hidden_dim, int) else hidden_dim:
        layers += [nn.Linear(in_dim, width), nn.GELU(), nn.Dropout(dropout)]
        in_dim = width
    return nn.Sequential(*layers, nn.Linear(in_dim, num_tasks))


class MultiOTiSBase(nn.Module):
    """Loads one OTiS encoder per entry of modality_paths.

    Args:
        modality_paths: {modality name: checkpoint path or None}. Names must not contain '.'.
        otis_size: 'base' | 'small' | 'large' | 'huge' (all encoders must have this size).
        num_tasks: number of output logits (classes for multi-class, labels for multi-label, targets
            for regression). The loss / activation is up to the training code.
        freeze_encoders: freeze the OTiS encoders (only the classifier(s) train). Frozen encoders are
            kept in eval mode.
        hidden_dim: None for linear classifier(s), else the hidden width(s) of an MLP classifier.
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
            print(f'[{type(self).__name__}] {m}: OTiS-{otis_size} from {path or "pretrained OTiS weights"} '
                  f'{self.encoders[m].backbone.otis_config}')

    def encode(self, ecg):
        """{modality: pooled feature (B, feature_dim)}."""
        return {m: enc(ecg) for m, enc in self.encoders.items()}
