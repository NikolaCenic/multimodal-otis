import torch
import torch.nn as nn

from multimodal_merge.models.base import MultiOTiSBase, make_classifier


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
