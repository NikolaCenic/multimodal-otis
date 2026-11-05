import sys
import os
import torch
import torch.nn as nn
from multimodal_clip.models.utils import BASE_DIR,  Shared
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "ecg_stenosis_cls"))
sys.path.insert(0, os.path.join(BASE_DIR, "ecg_stenosis_cls", "stence", "stenosis_classification", "otis"))

import echoing_ecg.src.model.echoingecg_model
for mod in list(sys.modules.keys()):
    if mod.startswith('echoing_ecg'):
        sys.modules['finetune.' + mod] = sys.modules[mod]

from ecg_stenosis_cls.stence.models import CLIPSegmentMIL

class AngioEncoder(Shared):
    def __init__(self, embedding_dim=512):
        super().__init__()
        self.backbone = CLIPSegmentMIL(clip_embed_dim=embedding_dim, frames_per_view=1)
    def freeze_encoder(self):
        print(f'Angio Encoder uses pretrained features,nothing to freeze!')

    def unfreeze_encoder(self):
        print(f'Angio Encoder uses pretrained features,nothing to unfreeze!')
            
    def forward(self, x, samples_cnt):
        clip_embedding, stenosis_logits =  self.backbone(x, samples_cnt)
        return clip_embedding, stenosis_logits
if __name__ == "__main__":
    print("Testing AngioEncoder...")
    angio_enc = AngioEncoder()
    angio_in = torch.randn(2, 3, 1, 1370, 512) # bs=2, samples=2, frames=1, tokens=1370, feat=512
    clip_embedding, stenosis_logits = angio_enc(angio_in, [3,2])
    print(f"clip embedding output shape: {clip_embedding.shape}")
    print(f"Stenosis logits shape: {stenosis_logits.shape}")
