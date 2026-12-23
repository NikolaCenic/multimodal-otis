import torch
import torch.nn as nn
import torch.nn.functional as F

from multimodal_merge.models.base import MultiOTiSBase, make_classifier


class TokenAttentionModel(MultiOTiSBase):
    """Token-level fusion: a single learned query attends over the patch tokens of all encoders.

    Per encoder: patch tokens (B, V, T, D) -> LayerNorm (one per encoder) -> optional averaging of
    neighbouring time patches. The tokens of all encoders are then concatenated along the sequence, and the
    output of the query's cross-attention goes to the classifier. The bias of each encoder's LayerNorm also
    lets the query tell the encoders apart.

    Args (others as in MultiOTiSBase):
        merge_tokens: average every `merge_tokens` neighbouring time patches within a lead (never across
            leads). <= 1 disables merging. If T is not divisible, the last window is shorter.
        num_heads: attention heads. None -> D // 64, as in OTiS.
        attn_dropout: dropout on the attention weights.
    """

    def __init__(self, modality_paths, otis_size='base', num_tasks=1, freeze_encoders=True,
                 hidden_dim=None, dropout=0.0, merge_tokens=1, num_heads=None, attn_dropout=0.0):
        super().__init__(modality_paths, otis_size, num_tasks, freeze_encoders, hidden_dim, dropout)
        D = self.feature_dim
        self.merge_tokens = merge_tokens
        self.token_norms = nn.ModuleDict({m: nn.LayerNorm(D, eps=1e-6) for m in self.modalities})
        self.query = nn.Parameter(torch.empty(1, 1, D))
        nn.init.trunc_normal_(self.query, std=D ** -0.5)
        self.attention = nn.MultiheadAttention(D, num_heads or D // 64, dropout=attn_dropout, batch_first=True)
        self.classifier = make_classifier(D, num_tasks, hidden_dim, dropout)

    def encode_tokens(self, ecg):
        """{modality: normed (and merged) patch tokens (B, V * T', D)}."""
        tokens = {}
        for m, enc in self.encoders.items():
            x = self.token_norms[m](enc.forward_tokens(ecg))  # (B, V, T, D)
            B, V, T, D = x.shape
            if self.merge_tokens > 1:
                x = x.reshape(B * V, T, D).transpose(1, 2)
                x = F.avg_pool1d(x, self.merge_tokens, ceil_mode=True).transpose(1, 2)
            tokens[m] = x.reshape(B, -1, D)
        return tokens

    def forward(self, ecg):
        tokens = torch.cat(list(self.encode_tokens(ecg).values()), dim=1)
        query = self.query.expand(tokens.shape[0], -1, -1)
        feature, _ = self.attention(query, tokens, tokens, need_weights=False)
        return self.classifier(feature.squeeze(1))
