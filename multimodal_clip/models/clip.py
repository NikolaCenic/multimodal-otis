import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from multimodal_clip.models.angio import AngioEncoder
class CLIPModel(nn.Module):
    def __init__(self, ecg_encoder, pairing_modality_encoder, embedding_dim=512):
        super().__init__()
        self.ecg_encoder = ecg_encoder
        self.pairing_modality_encoder = pairing_modality_encoder
        
        # Projection heads
        self.proj_x = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim)
        )
        self.proj_y = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim)
        )
        
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.log(torch.tensor(1 / 0.07)))

    def forward(self, x, y, metadata:Optional[dict]=None):
        feat_x = self.ecg_encoder(x)
        if isinstance(self.pairing_modality_encoder, AngioEncoder):
            y = self.pairing_modality_encoder(y, metadata['num_views'])
        else:
            y = self.pairing_modality_encoder(y)
            
        if isinstance(y, tuple):
            feat_y, logits = y
        else:
            feat_y, logits = y, None
        feat_x = self.proj_x(feat_x)
        feat_y = self.proj_y(feat_y)
        
        # Normalize features
        feat_x = F.normalize(feat_x, dim=-1)
        feat_y = F.normalize(feat_y, dim=-1)
        
        return feat_x, feat_y, logits
