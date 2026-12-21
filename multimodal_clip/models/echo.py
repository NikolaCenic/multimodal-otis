import sys
import os
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from multimodal_clip.models.utils import BASE_DIR, Shared
import torch.nn.functional as F

sys.path.insert(0, os.path.join(BASE_DIR, "echo2ecg"))

from echo2ecg.echo.models.EchoViewAggregator import EchoViewAggregator
from multimodal_clip.models.utils import load_echoprime_encoder

ECHO2ECG = '/home/nikolac/multimodal-otis/echo2ecg/model_weights/echo2ecg.ckpt'

class EchoEncoder(Shared):
    def __init__(self,embedding_dim=512, tasks=[('LVEF', 3)]):
        super().__init__()
        self.tasks = tasks
        cfg = OmegaConf.create(torch.load(ECHO2ECG, weights_only=False)['cfg'])
        views_aggregator_dim = 512
        self.echo_views_aggregator = EchoViewAggregator(cfg=cfg, embed_dim=views_aggregator_dim, num_tasks=len(tasks))
        self.fc = nn.Linear(views_aggregator_dim, embedding_dim)
        
        if len(tasks) > 0:
            self.task_heads = nn.ModuleList([
                nn.Sequential(
                    nn.ReLU(),nn.Linear(views_aggregator_dim, task_nodes)
                ) for _, task_nodes in tasks
            ])

    def forward(self, tokens, num_views):
        # Aggregator expects (B, Views, D), MVIT returns (B, D)
        
        mask = torch.ones(tokens.shape[:2]).to(tokens.device)

        for ind, num_views in enumerate(num_views):
            mask[ind, :num_views] = 0
        tokens = F.normalize(tokens, dim=-1)
        if len(self.tasks) > 0:
            aggregated, tasks_embedings = self.echo_views_aggregator(tokens, mask)
            aggregated = self.fc(aggregated)
            task_preds = torch.cat([self.task_heads[i](tasks_embedings[:, i, :]) for i in range( len(self.tasks))], dim=-1)
            return aggregated, task_preds
        else:
            return self.fc(self.echo_views_aggregator(tokens, mask))

if __name__ == "__main__":
    print("Testing EchoEncoder...")
    echo_enc = EchoEncoder(embedding_dim=128)
    echo_enc.unfreeze_encoder()
    echo_enc.freeze_encoder()
    echo_in = torch.randn(2, 16, 3, 224, 224)
    echo_out = echo_enc(echo_in)
    if isinstance(echo_out, tuple):
        print(f"EchoEncoder output shape: {echo_out[0].shape}, task preds shape: {echo_out[1].shape}")
    else:
        print(f"EchoEncoder output shape: {echo_out.shape}")
