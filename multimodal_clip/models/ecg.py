import sys
import os
import torch
import torch.nn as nn
from multimodal_clip.models.utils import BASE_DIR

sys.path.insert(0, os.path.join(BASE_DIR, "otis_v2"))

from models_encoder import otis_base, otis_small, otis_large, otis_huge
from multimodal_clip.models.utils import WEIGHTS

class ECGEncoder(nn.Module):
    def __init__(self, size='base', embedding_dim=512):
        super().__init__()
        self.size = size
        if size == 'base':
            self.model = otis_base(input_size=(1, 12, 5000), patch_size=(1, 24), num_register_tokens=4, num_classes=0, attention_sink=True)  # feature = normed CLS token
            self.projector = nn.Linear(192, embedding_dim)
        elif size == 'small':
            self.model = otis_small(input_size=(1, 12, 5000), patch_size=(1, 24), num_register_tokens=4, num_classes=0, attention_sink=True)  # feature = normed CLS token
            self.projector = nn.Linear(256, embedding_dim)
        elif size == 'large':
            self.model = otis_large(input_size=(1, 12, 5000), patch_size=(1, 24), num_register_tokens=4, num_classes=0, attention_sink=True)  # feature = normed CLS token
            self.projector = nn.Linear(320, embedding_dim)
        elif size == 'huge':
            self.model = otis_huge(input_size=(1, 12, 5000), patch_size=(1, 24), num_register_tokens=4, num_classes=0, attention_sink=True)  # feature = normed CLS token
            self.projector = nn.Linear(448, embedding_dim)
        else:
            raise ValueError(f"Unknown size: {size}")
            
        weights_file = os.path.join(BASE_DIR, f"otis_v2/weights/otisv2_{size}.pth")
        
        if os.path.exists(weights_file):
            ckpt = torch.load(weights_file, map_location="cpu", weights_only=False)
            missing_keys, unexpected_keys = self.model.load_state_dict(ckpt["model"], strict=False)

            print("Weights in the model but MISSING from the checkpoint file:")
            print(missing_keys)

            print("\nWeights in the checkpoint file but NOT PRESENT in the model:")
            print(unexpected_keys)
            
            print(f'ECGEncoder loaded from {weights_file}')
        else:
            print(f'Warning: Weights file not found: {weights_file}. Model initialized with random weights.')

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.model(x)
        x = self.projector(x)
        return x

if __name__ == "__main__":
    print("Testing ECGEncoder...")
    ecg_enc = ECGEncoder(size='base')
    ecg_in = torch.randn(2, 12, 5000)
    ecg_out = ecg_enc(ecg_in)
    print(f"ECGEncoder output shape: {ecg_out.shape}")
