import torch
import torch.nn as nn
from multimodal_clip.models.ecg import ECGEncoder

class LabTestReconstructor(nn.Module):
    def __init__(self, num_lab_tests, ecg_model_size='base', embedding_dim=512):
        """
        A model that reconstructs lab tests from an ECG signal.

        Args:
            num_lab_tests (int): The number of individual lab tests to predict.
            embedding_dim (int): The dimensionality of the ECG embedding (and intermediate features).
        """
        super().__init__()
        # ECG encoder to get the embedding from raw ECG
        self.ecg_encoder = ECGEncoder(size=ecg_model_size, embedding_dim=embedding_dim)
        
        # N regression heads for each lab test
        # We use small MLPs as heads for better capacity than simple linear layers.
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embedding_dim, embedding_dim // 2),
                nn.ReLU(),
                nn.Linear(embedding_dim // 2, 1)
            ) for _ in range(num_lab_tests)
        ])

    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x (torch.Tensor): Raw ECG signal of shape (batch, 12, 5000).
            
        Returns:
            torch.Tensor: Reconstructed lab tests of shape (batch, num_lab_tests).
        """
        # Embed the ECG the same way as the ECG encoder
        # shape: (batch, embedding_dim)
        embedding = self.ecg_encoder(x)
        
        # Pass the embedding through each of the N heads
        # Each head(embedding) produces (batch, 1)
        reconstructions = [head(embedding) for head in self.heads]
        
        # Concatenate outputs into (batch, num_lab_tests)
        return torch.cat(reconstructions, dim=1)

if __name__ == "__main__":
    print("Testing LabTestReconstructor...")
    num_tests = 5
    embedding_dim = 128
    model = LabTestReconstructor(num_lab_tests=num_tests, embedding_dim=embedding_dim)
    
    # Example input: (batch, channels, length)
    ecg_in = torch.randn(2, 12, 5000)
    output = model(ecg_in)
    
    print(f"Input shape: {ecg_in.shape}")
    print(f"Output shape: {output.shape}")
    assert output.shape == (2, num_tests), f"Expected shape (2, {num_tests}), got {output.shape}"
    print("Test passed!")
