import torch
import torchvision    
import sys
import os
import torch.nn as nn

BASE_DIR = "/home/nikolac/multimodal-otis"
sys.path.insert(0, os.path.join(BASE_DIR, "cmr_transformer"))

import cmr_transformer.model_factory as model_factory
WEIGHTS = {'EchoPrime':'/home/nikolac/multimodal-otis/echo2ecg/echoprime_weights/echo_prime_encoder.pt',
           'OTISv2':'/home/nikolac/multimodal-otis/otis_v2/weights/otisv2_base.pth',
           'CMRTransformer':'/home/nikolac/multimodal-otis/cmr_transformer/model_weights/epoch=599-step=124200.ckpt',
           'SegmentMIL':True}


class Shared(nn.Module):
    def freeze_encoder(self):
        if not hasattr(self, 'encoder'):
            return
        for p in self.encoder.parameters():
            p.requires_grad = False
        print(f'Encoder of CMREncoder frozen!')
        count_params(self)
        
        
    def unfreeze_encoder(self):
        for p in self.encoder.parameters():
            if not p.requires_grad:
                p.requires_grad = True
        print(f'Encoder of CMREncoder unfrozen!')
        count_params(self)
        
        
def load_echoprime_encoder():
    model = torchvision.models.video.mvit_v2_s()
    model.head[-1] = torch.nn.Linear(model.head[-1].in_features, 512)
    sd = torch.load(WEIGHTS['EchoPrime'])
    model.load_state_dict(sd)
    print(f"EchoPrime encoder loaded from: {WEIGHTS['EchoPrime']}")
    return model

def load_cmr_encoder():
    model = model_factory.Cardiac_MRI_Encoder('mvit', 50, 512, 1, None, 16, 'linear', True)
    model = model_factory.load_contrastive_pretrained_weights(model, WEIGHTS['CMRTransformer'])
    print(f"CMRTransformer encoder loaded from: {WEIGHTS['CMRTransformer']}")
    
    return model


def count_params(model):
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total:     {total:,}")
        print(f"Trainable: {trainable:,}")
        print(f"Frozen:    {total - trainable:,}")
        return trainable