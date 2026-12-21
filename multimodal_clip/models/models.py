import os
import torch

# Import individual encoders and the clip model
from multimodal_clip.models.ecg import ECGEncoder
from multimodal_clip.models.angio import AngioEncoder
from multimodal_clip.models.echo import EchoEncoder
from multimodal_clip.models.cmr import CMREncoder
from multimodal_clip.models.cxr import CXREncoder
from multimodal_clip.models.lab_test import LabTestReconstructor
from multimodal_clip.models.clip import CLIPModel

if __name__ == "__main__":
    d = torch.load('/home/nikolac/multimodal-otis/echo2ecg/model_weights/echo2ecg.ckpt', weights_only=False)
    #print(d.keys())
    #print(d['cfg'])
    #exit()
    embedding_dim = 128
    print("Testing ECGEncoder...")
    ecg_enc = ECGEncoder(embedding_dim=embedding_dim)
    ecg_in = torch.randn(2, 12, 5000)
    ecg_out = ecg_enc(ecg_in)
    print(f"ECGEncoder output shape: {ecg_out.shape}")
    '''
    print("Testing AngioEncoder...")
    angio_enc = AngioEncoder(embedding_dim=embedding_dim)
    angio_in = torch.randn(2, 2, 3, 518, 518)
    angio_out = angio_enc(angio_in)
    print(f"AngioEncoder output shape: {angio_out.shape}")
    '''
    print("Testing EchoEncoder...")
    echo_enc = EchoEncoder(embedding_dim=embedding_dim)
    echo_in = torch.randn(2, 16, 3, 224, 224)
    echo_out = echo_enc(echo_in)
    print(f"EchoEncoder output shape: {echo_out.shape}")
    
    print("Testing CMREncoder...")
    cmr_enc = CMREncoder(embedding_dim=embedding_dim)
    cmr_in = torch.randn(2, 16, 3, 224, 224)
    cmr_out = cmr_enc(cmr_in)
    print(f"CMREncoder output shape: {cmr_out.shape}")

    print("Testing LabTestReconstructor...")
    lab_reconstructor = LabTestReconstructor(embedding_dim=embedding_dim)
    lab_out = lab_reconstructor(ecg_in)
    print(f"LabTestReconstructor output: {lab_out.shape}")

    print("Testing CLIPModel (ECG + CMR)...")
    clip_model = CLIPModel(ecg_enc, cmr_enc, embedding_dim=embedding_dim)
    feat_x, feat_y, logit_scale = clip_model(ecg_in, cmr_in)
    print(f"CLIPModel feat_x shape: {feat_x.shape}, feat_y shape: {feat_y.shape}, logit_scale: {logit_scale.item()}")
