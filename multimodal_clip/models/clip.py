import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from multimodal_clip.models.angio import AngioEncoder
from multimodal_clip.models.echo import EchoEncoder

class CLIPModel(nn.Module):
    def __init__(self, ecg_encoder, pairing_modality_encoder, embedding_dim=512, probe_out_dim=None):
        super().__init__()
        self.ecg_encoder = ecg_encoder
        self.pairing_modality_encoder = pairing_modality_encoder
         
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.log(torch.tensor(1 / 0.07)))

        if probe_out_dim is not None:
            # plain linear probe on the (unnormalized) ECG embedding; used only for online eval
            self.ecg_probe = nn.Linear(embedding_dim, probe_out_dim)
        else:
            self.ecg_probe = None
        
    def forward(self, x, y, metadata:Optional[dict]=None):
        feat_x = self.ecg_encoder(x)
        if isinstance(self.pairing_modality_encoder, AngioEncoder):
            y = self.pairing_modality_encoder(y, metadata['num_views'])
        elif isinstance(self.pairing_modality_encoder, EchoEncoder):
            y = self.pairing_modality_encoder(y, metadata['num_views'])
        else:
            y = self.pairing_modality_encoder(y)

        if isinstance(y, tuple):
            feat_y, logits = y
        else:
            feat_y, logits = y, None


        # Normalize features (already projected to embedding dim in ecg and the other modality encoder)
        feat_x_proj = F.normalize(feat_x, dim=-1)
        feat_y_proj = F.normalize(feat_y, dim=-1)

        return feat_x_proj, feat_y_proj, logits
