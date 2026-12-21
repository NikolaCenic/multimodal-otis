import torch
import torch.nn as nn
from multimodal_clip.models.ecg import ECGEncoder
from multimodal_clip.datasets.ecg_labs import REGRESSION_LABS


class LabTestReconstructor(nn.Module):
    def __init__(self, ecg_model_size='base', embedding_dim=512, head_hidden_dim=256, head_dropout=0.1):
        super().__init__()
        self.ecg_encoder = ECGEncoder(size=ecg_model_size, embedding_dim=embedding_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden_dim, len(REGRESSION_LABS)),
        )

    def forward(self, x):
        """
        Args:
            x: ECG signal (batch, 12, 5000)
        Returns:
            preds: (batch, len(REGRESSION_LABS))
        """
        return self.head(self.ecg_encoder(x))


if __name__ == '__main__':
    model = LabTestReconstructor(embedding_dim=128)
    ecg_in = torch.randn(2, 12, 5000)
    out = model(ecg_in)
    print(f'Input: {ecg_in.shape}  Output: {out.shape}')  # (2, 30)
