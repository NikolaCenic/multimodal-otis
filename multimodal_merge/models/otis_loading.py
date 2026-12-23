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


def build_otis(size='base', pool='cls', attention_sink=True):
    """OTiS backbone without head. forward(x: (B, 1, 12, 5000)) -> (B, OTIS_DIMS[size]).

    The defaults match multimodal_clip's current ECGEncoder: normed CLS token, attention sink as in the
    OTiS pretraining. pool='mean' (patch-token mean + fc_norm) with attention_sink=False is what ECG
    encoders trained before that change use.
    """
    if pool not in ('cls', 'mean'):
        raise ValueError(f"Unknown pool {pool!r}, expected 'cls' or 'mean'")
    if size not in OTIS_FACTORIES:
        raise ValueError(f'Unknown OTiS size {size!r}, expected one of {list(OTIS_FACTORIES)}')
    return OTIS_FACTORIES[size](input_size=ECG_INPUT_SIZE, patch_size=(1, 24), num_register_tokens=4,
                                num_classes=0, global_pool=pool == 'mean', attention_sink=attention_sink)


def detect_otis_config(sd):
    """{'pool', 'attention_sink'} an OTiS state dict was trained with, read from its keys."""
    return {'pool': 'mean' if 'fc_norm.weight' in sd else 'cls',
            'attention_sink': any(k.startswith('blocks.') and k.endswith('.attn.sink_logit') for k in sd)}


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


def load_otis(path=None, size='base', config=None):
    """OTiS backbone with weights from `path` (any format above); None -> the OTiS pretrained weights.

    Pooling and attention sink are detected from the checkpoint and stored as `model.otis_config`.
    `config` ({'pool', 'attention_sink'}) forces them instead, e.g. to get the pretrained weights in the
    form older encoders were initialized from. Only the raw pretraining checkpoint can be forced to a
    different config; for a fine-tuned encoder a mismatch is an error.
    """
    path = path or pretrained_otis_path(size)
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    sd, is_raw = extract_backbone_state_dict(ckpt)
    detected = detect_otis_config(sd)
    if config is None:
        config = detected
    elif config != detected and not is_raw:
        raise ValueError(f'{path} was trained with {detected}, but {config} is required.')
    model = build_otis(size, **config)
    model.otis_config = dict(config)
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

    def forward_tokens(self, ecg):
        """ECG (B, 12, 5000) -> patch tokens after the last block (B, V leads, T time patches, D).

        Same as the backbone's forward_features without masking, but before the mean pooling. CLS and
        register tokens are dropped and no norm is applied.
        """
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            m = self.backbone
            x = m.patch_embed(ecg.unsqueeze(1))  # (B, D, V, T)
            B, D, V, T = x.shape
            x = x.flatten(2).transpose(1, 2)
            x = torch.cat((m.cls_token.expand(B, -1, -1), m.register_tokens.expand(B, -1, -1), x), dim=1)
            x = m.pos_drop(x)
            for blk in m.blocks:
                x = blk(x, V=V, T=T)
            return x[:, 1 + m.num_register_tokens:].reshape(B, V, T, D)

    def forward(self, ecg):
        if self.frozen:
            with torch.no_grad():
                return self.backbone(ecg.unsqueeze(1))
        return self.backbone(ecg.unsqueeze(1))
