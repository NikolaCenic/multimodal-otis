"""Build OTiS ECG backbones and load them from any of the checkpoint formats produced in this repo."""
import os
import sys

import torch
import torch.nn as nn

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(BASE_DIR, 'otis_v2'))

from models_encoder import otis_base, otis_huge, otis_large, otis_small  # noqa: E402

OTIS_FACTORIES = {'base': otis_base, 'small': otis_small, 'large': otis_large, 'huge': otis_huge}
OTIS_DIMS = {'base': 192, 'small': 256, 'large': 320, 'huge': 448}
ECG_INPUT_SIZE = (1, 12, 5000)


def pretrained_otis_path(size):
    return os.path.join(BASE_DIR, 'otis_v2', 'weights', f'otisv2_{size}.pth')


def build_otis(size='base'):
    """OTiS backbone exactly as used by multimodal_clip's ECGEncoder: global (mean) pooling over patch
    tokens + fc_norm, no head. forward(x: (B, 1, 12, 5000)) -> (B, OTIS_DIMS[size])."""
    if size not in OTIS_FACTORIES:
        raise ValueError(f'Unknown OTiS size {size!r}, expected one of {list(OTIS_FACTORIES)}')
    return OTIS_FACTORIES[size](input_size=ECG_INPUT_SIZE, patch_size=(1, 24), num_register_tokens=4,
                                num_classes=0, global_pool=True)


def extract_backbone_state_dict(ckpt):
    """Return (otis_state_dict, is_raw_pretrained) from any supported checkpoint:

    - standalone ECG encoder (best_/last_ecg_encoder*.pth): {'model.*', 'projector.*'}
    - full CLIP checkpoint (best_/last_model_<modality>*.pth): {'ecg_encoder_state_dict': ...}
    - full lab-reconstruction checkpoint: {'model_state_dict': {'ecg_encoder.model.*', ...}}
    - raw OTiS pretraining checkpoint (otisv2_<size>.pth): {'model': {...}}
    """
    is_raw = False
    if 'ecg_encoder_state_dict' in ckpt:
        sd = ckpt['ecg_encoder_state_dict']
    elif 'model_state_dict' in ckpt:
        sd = {k[len('ecg_encoder.'):]: v for k, v in ckpt['model_state_dict'].items() if k.startswith('ecg_encoder.')}
    elif 'model' in ckpt and isinstance(ckpt['model'], dict):
        sd, is_raw = ckpt['model'], True
    else:
        sd = ckpt
    if any(k.startswith('model.') for k in sd):  # ECGEncoder wrapper: keep the backbone, drop the projector
        sd = {k[len('model.'):]: v for k, v in sd.items() if k.startswith('model.')}
    if not sd:
        raise ValueError('No OTiS ECG encoder weights found in checkpoint.')
    return sd, is_raw


def load_otis(path=None, size='base'):
    """OTiS backbone with weights from `path` (any format above); None -> the OTiS pretrained weights."""
    model = build_otis(size)
    path = path or pretrained_otis_path(size)
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    sd, is_raw = extract_backbone_state_dict(ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if is_raw:
        # the pretraining checkpoint has no fc_norm / fixed pos_embed and carries decoder / teacher weights
        missing = [k for k in missing if not k.startswith(('fc_norm', 'pos_embed'))]
        unexpected = []
    if missing or unexpected:
        raise RuntimeError(f'{path} does not match an OTiS-{size} ECG encoder.\n'
                           f'Missing: {missing}\nUnexpected: {unexpected}')
    return model


class OTiSFeatureExtractor(nn.Module):
    """ECG (B, 12, 5000) -> pooled OTiS feature (B, D). Optionally frozen (kept in eval mode)."""

    def __init__(self, path=None, size='base', freeze=True):
        super().__init__()
        self.backbone = load_otis(path, size)
        self.out_dim = OTIS_DIMS[size]
        self.frozen = freeze
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()  # no dropout / drop-path in a frozen backbone
        return self

    def forward(self, ecg):
        if self.frozen:
            with torch.no_grad():
                return self.backbone(ecg.unsqueeze(1))
        return self.backbone(ecg.unsqueeze(1))
