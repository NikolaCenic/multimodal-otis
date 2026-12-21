import sys
import os
import torch
import torch.nn as nn
from multimodal_clip.models.utils import BASE_DIR, Shared

sys.path.insert(0, os.path.join(BASE_DIR, "cmr_transformer"))

from multimodal_clip.models.utils import load_cmr_encoder

class CMREncoder(Shared):
    def __init__(self, embedding_dim=512):
        super().__init__()
        self.encoder = load_cmr_encoder()
    
        last_layer = self.encoder.video_proj
        if isinstance(last_layer, nn.Sequential):
            last_layer = last_layer[-1]
        out_size  = last_layer.out_features
        self.clip_projector = nn.Linear(out_size, embedding_dim)
        self.regression_head = nn.Sequential(
                            nn.ReLU(),nn.Linear(out_size, 1),
                        )

        
    def forward(self, x):
        import torch.nn.functional as F
        # x: (B, N, C, H, W) or (B, C, H, W)
        if x.dim() == 4:
            x = x.unsqueeze(1) # Add N=1 dimension: (B, 1, C, H, W)
        
        # Convert to (B, C, N, H, W) for mvit
        x = x.transpose(1, 2)
        
        if x.shape[2:] != (16, 224, 224):
            pad_t = max(0, 16 - x.shape[2])
            pad_h = max(0, 224 - x.shape[3])
            pad_w = max(0, 224 - x.shape[4])
            
            # F.pad format for 5D tensor (B, C, T, H, W) is (W_left, W_right, H_top, H_bottom, T_front, T_back)
            pad_w_l = pad_w // 2
            pad_w_r = pad_w - pad_w_l
            pad_h_t = pad_h // 2
            pad_h_b = pad_h - pad_h_t
            
            x = F.pad(x, (pad_w_l, pad_w_r, pad_h_t, pad_h_b, 0, pad_t), mode='constant', value=0)
        
        # Forward through CMR encoder
        features = self.encoder(x)
        clip_vector = self.clip_projector(features)
        preds = self.regression_head(features).squeeze(-1)
        return clip_vector, preds

if __name__ == "__main__":
    def count_params(model):
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total:     {total:,}")
        print(f"Trainable: {trainable:,}")
        print(f"Frozen:    {total - trainable:,}")
        return trainable
    os.environ['XFORMERS_DISABLED'] = '1'
    print("Testing CMREncoder...")
    cmr_enc = CMREncoder()
    cmr_enc.unfreeze_encoder()

    cmr_enc.freeze_encoder()
    cmr_in = torch.randn(2, 16, 3, 224, 224)
    cmr_out = cmr_enc(cmr_in)
    print(cmr_enc.encoder)
    print(f"CMREncoder output shape: {cmr_out.shape}")
