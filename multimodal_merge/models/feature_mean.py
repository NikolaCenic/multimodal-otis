import torch

from multimodal_merge.models.base import MultiOTiSBase, make_classifier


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
