import torch

from multimodal_merge.models.base import MultiOTiSBase, make_classifier


class FeatureConcatModel(MultiOTiSBase):
    """Feature-level fusion by concatenating the pooled features (in modality_paths order), then one classifier."""

    def __init__(self, modality_paths, otis_size='base', num_tasks=1, freeze_encoders=True,
                 hidden_dim=None, dropout=0.0):
        super().__init__(modality_paths, otis_size, num_tasks, freeze_encoders, hidden_dim, dropout)
        self.classifier = make_classifier(self.feature_dim * len(self.modalities), num_tasks, hidden_dim, dropout)

    def forward(self, ecg):
        features = torch.cat(list(self.encode(ecg).values()), dim=-1)
        return self.classifier(features)
