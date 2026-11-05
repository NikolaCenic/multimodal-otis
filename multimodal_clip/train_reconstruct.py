import os
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import hydra
from omegaconf import DictConfig, OmegaConf
import logging
import wandb
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from tqdm import tqdm

from multimodal_clip.datasets.ecg_labs import ECGLabsDataset, LAB_TESTS
from multimodal_clip.datasets.utils import TrainSetting
from multimodal_clip.models.lab_test import LabTestReconstructor
LOG_EVERY_N_EPOCHS = 1
logger = logging.getLogger(__name__)
def prepare_batch(batch, device):
    ecg, labs = batch
    ecg = ecg.to(device)
    labs = labs.to(device)
    return ecg, labs

def log_batch(ecg, y_true, y_pred, epoch, setting: str):
    import plotly.graph_objects as go
    
    ecg_sample = ecg[0].cpu()
    y_t = y_true.cpu().numpy()
    y_p = y_pred.cpu().detach().numpy()
    
    # Plot ECG
    fig = plt.figure(figsize=(24, 10))
    gs_ecg = fig.add_gridspec(12, 1, hspace=0)
    ecg_np = ecg_sample.numpy() if hasattr(ecg_sample, 'numpy') else ecg_sample
    for lead in range(12):
        ax = fig.add_subplot(gs_ecg[lead, 0])
        ax.plot(ecg_np[lead], linewidth=2.0)
        ax.set_ylabel(f"L{lead+1}")
        ax.set_yticks([-2.5, 0, 2.5, 5])
        ax.margins(x=0)
        if lead < 11:
            ax.set_xticks([])

    plt.tight_layout()
    wandb.log({f"{setting} data/ecg_sample": wandb.Image(fig, caption=f"Epoch {epoch}")})
    plt.close(fig)

    # Plot Labs Reconstruction as Interactive Plotly Scatter for the entire batch
    fig_labs = go.Figure()
    
    has_valid_data = False
    for i, lab_name in enumerate(LAB_TESTS):
        valid_idx = ~np.isnan(y_t[:, i])
        if np.sum(valid_idx) > 0:
            has_valid_data = True
            fig_labs.add_trace(go.Scatter(
                x=y_t[valid_idx, i],
                y=y_p[valid_idx, i],
                mode='markers',
                name=lab_name,
                marker=dict(size=14, opacity=0.8),
                hovertemplate='Actual: %{x:.3f}<br>Reconstructed: %{y:.3f}<br>Lab: ' + lab_name
            ))
            
    if has_valid_data:
        min_val = min(np.nanmin(y_t), np.nanmin(y_p))
        max_val = max(np.nanmax(y_t), np.nanmax(y_p))
        
        # Add ideal y=x line
        fig_labs.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Ideal (y=x)',
            line=dict(color='black', dash='dash')
        ))
        
        fig_labs.update_layout(
            title=f'Lab Tests Reconstruction (Batch, Epoch {epoch})',
            xaxis_title='Actual Normalized Value',
            yaxis_title='Reconstructed Normalized Value',
            width=800,
            height=800
        )
        wandb.log({f"{setting}/labs_reconstruction": fig_labs})

def train_epoch(model, dataloader, optimizer, criterion, device, epoch, cfg):
    model.train()
    total_loss = 0.0
    steps = 0
    
    for batch_idx, batch in tqdm(enumerate(dataloader), total=len(dataloader), desc=f'Train epoch {epoch}'):
        # ECGLabsDataset returns ECG shape [5000, 12]
        # LabTestReconstructor expects [batch, 12, 5000]
        ecg, labs = prepare_batch(batch, device=device)
        optimizer.zero_grad()
        preds = model(ecg)
        
        # Mask out NaN values in lab tests
        mask = ~torch.isnan(labs)
        
        if mask.sum() == 0:
            continue
            
        loss = criterion(preds[mask], labs[mask])
        loss.backward()
        
        # Add gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        steps += 1
        
        if epoch % LOG_EVERY_N_EPOCHS == 0 and batch_idx == 0:
            log_batch(ecg, labs, preds, epoch, setting='Train')
            
        wandb.log({"Train/batch_loss": loss.item()})
            
    return total_loss / steps if steps > 0 else 0.0

def eval_epoch(model, dataloader, criterion, device, epoch, cfg):
    model.eval()
    total_loss = 0.0
    steps = 0
    
    with torch.no_grad():
        for batch_idx, batch in tqdm(enumerate(dataloader), total=len(dataloader), desc=f'Valid epoch {epoch}'):
            ecg, labs = prepare_batch(batch, device=device)

            preds = model(ecg)
            mask = ~torch.isnan(labs)
            
            if mask.sum() == 0:
                continue
                
            loss = criterion(preds[mask], labs[mask])
            total_loss += loss.item()
            steps += 1
            
            if epoch % LOG_EVERY_N_EPOCHS == 0 and batch_idx == 0:
                log_batch(ecg, labs, preds, epoch, setting='Valid')
            
    return total_loss / steps if steps > 0 else 0.0


@hydra.main(version_base=None, config_path="configs", config_name="reconstruct_config")
def train(cfg: DictConfig):
    logger.info(f"Training configuration:\n{OmegaConf.to_yaml(cfg)}")
    
    timestamp = datetime.now().strftime("%d_%m_%Y-%H-%M")
    run_name = f"lab_{timestamp}"
    output_dir = os.path.join("checkpoints", f"lab_reconstruct_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    wandb.init(
        project="multimodal_clip",
        config=OmegaConf.to_container(cfg, resolve=True),
        name=run_name
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    print(f"Instantiating model for {len(LAB_TESTS)} lab tests: {LAB_TESTS}")
    # LabTestReconstructor config is slightly different from CLIPModel, we pass embedding_dim
    model = LabTestReconstructor(num_lab_tests=len(LAB_TESTS), ecg_model_size=cfg.model.ecg_model_size, embedding_dim=cfg.model.embedding_dim).to(device)
    
    criterion = nn.MSELoss().to(device)

    # Dataset and Dataloader
    train_dataset = ECGLabsDataset(setting=TrainSetting.TRAIN, num_samples=cfg.train.num_samples)
    val_dataset = ECGLabsDataset(setting=TrainSetting.VALID, num_samples=cfg.train.num_samples)
    
    train_dataloader = DataLoader(train_dataset, batch_size=cfg.train.batch_size, shuffle=True, num_workers=cfg.train.num_workers)
    val_dataloader = DataLoader(val_dataset, batch_size=cfg.train.batch_size, shuffle=False, num_workers=cfg.train.num_workers)

    # Optimizer and Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)

    best_val_loss = float('inf')

    # Training loop
    for epoch in range(cfg.train.epochs):
        avg_train_loss = train_epoch(model, train_dataloader, optimizer, criterion, device, epoch, cfg)
        avg_val_loss = eval_epoch(model, val_dataloader, criterion, device, epoch, cfg)
        
        logger.info(f"Epoch {epoch} complete | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
        
        wandb.log({
            "epoch": epoch,
            "Train/epoch_loss": avg_train_loss,
            "Valid/epoch_loss": avg_val_loss,
            "lr": scheduler.get_last_lr()[0]
        })
        
        # Checkpointing
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            ckpt_path = os.path.join(output_dir, "best_model_lab_reconstructor.pth")
            torch.save(model.state_dict(), ckpt_path)
            logger.info(f"Saved new best model with validation loss {best_val_loss:.4f} to {ckpt_path}")
            
        scheduler.step()

    wandb.finish()

if __name__ == "__main__":
    train()
