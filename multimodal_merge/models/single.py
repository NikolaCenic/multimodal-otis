from multimodal_merge.models.base import MultiOTiSBase, make_classifier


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
