import torch
import torch.nn as nn

from multimodal_clip.models.utils import Shared

# Microsoft RAD-DINO (DINOv2 ViT-B/14 trained on ~880k chest X-rays): CLS embedding dimension.
# The backbone is never run during training: its CLS features are precomputed for all MIMIC-CXR
# images by /opt/data/mimic-cxr/extract_cxr_embeddings.py and loaded by datasets/ecg_cxr.py.
RAD_DINO_DIM = 768


class CXREncoder(Shared):
    """Linear projection of precomputed RAD-DINO CLS features (B, 768) into the shared CLIP space."""

    def __init__(self, embedding_dim=512):
        super().__init__()
        self.clip_projector = nn.Linear(RAD_DINO_DIM, embedding_dim)

    def freeze_encoder(self):
        print('CXREncoder uses precomputed RAD-DINO features, no backbone to freeze.')

    def unfreeze_encoder(self):
        raise RuntimeError('CXREncoder uses precomputed RAD-DINO features; there is no backbone to unfreeze.')

    def forward(self, x):
        return self.clip_projector(x.float())


if __name__ == '__main__':
    enc = CXREncoder(embedding_dim=128)
    print('features ->', enc(torch.randn(2, RAD_DINO_DIM)).shape)
