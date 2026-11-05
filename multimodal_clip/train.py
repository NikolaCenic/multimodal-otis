import os
from datetime import datetime
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import hydra
from omegaconf import DictConfig, OmegaConf
import logging
import wandb
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.decomposition import PCA

from datasets.ecg_angio import ECGAngioDataset
from datasets.ecg_echo import ECGEchoDataset
from datasets.ecg_cmr import ECGCMRDataset
from datasets.utils import TrainSetting
import numpy as np
from tqdm import tqdm

from multimodal_clip.models.models import ECGEncoder, AngioEncoder, EchoEncoder, CMREncoder, CLIPModel
from loss import CLIPLoss
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import accuracy_score, roc_auc_score
LOG_EVERY_N_EPOCHS = 1
logger = logging.getLogger(__name__)
def prepare_batch(batch, device, pairing_modality):
    if pairing_modality == 'cmr':
        paired_modality = batch['cmr']
        task_labels = batch.get('label')
        del batch['cmr']
        if 'label' in batch:
            del batch['label']
        
    elif pairing_modality == 'echo':
        paired_modality = batch['echo']
        task_labels = batch['lvef_class']
        del batch['echo']
        del batch['lvef_class']
        
    elif pairing_modality == 'angiography':
        paired_modality = batch['angio']
        task_labels = batch['stenosis_targets']
        del batch['angio']
        del batch['stenosis_targets']
    ecg = batch['ecg'].to(device).float()
    del batch['ecg']
    paired_modality = paired_modality.to(device).float()
    
    return ecg, paired_modality, task_labels, batch
def log_batch(x, y, modality_y, epoch, setting:str):
    ecg = x[0].cpu()
    y_sample = y[0].cpu()
    
    fig = plt.figure(figsize=(24, 45))
    gs_main = fig.add_gridspec(2, 1, height_ratios=[1, 2])
    
    # Plot ECG
    gs_ecg = gs_main[0].subgridspec(12, 1, hspace=0)
    ecg_np = ecg.numpy()
    for lead in range(12):
        ax = fig.add_subplot(gs_ecg[lead, 0])
        ax.plot(ecg_np[lead], linewidth=2.0)
        ax.set_ylabel(f"L{lead+1}")
        ax.set_yticks([-2.5, 0, 2.5, 5])
        ax.margins(x=0)
        if lead < 11:
            ax.set_xticks([])

    if modality_y == 'cmr':
        num_views = y_sample.shape[0]
        cols = 4
        rows = int(np.ceil(num_views / cols))
        if rows == 0: rows = 1
        gs_img = gs_main[1].subgridspec(rows, cols, hspace=0.05, wspace=0.05)
        for i in range(num_views):
            r = i // cols
            c = i % cols
            ax = fig.add_subplot(gs_img[r, c])
            frame = y_sample[i].numpy()
            ax.imshow(frame, cmap='gray')
            ax.axis('off')
            
    elif modality_y == 'echo':
        num_views = y_sample.shape[0]
        cols = 4
        rows = int(np.ceil(num_views / cols))
        if rows == 0: rows = 1
        gs_img = gs_main[1].subgridspec(rows, cols, hspace=0.05, wspace=0.05)
        for i in range(num_views):
            r = i // cols
            c = i % cols
            ax = fig.add_subplot(gs_img[r, c])
            frame = y_sample[i].permute(1, 2, 0).numpy()
            frame = (frame - frame.min()) / (frame.max() - frame.min() + 1e-8)
            if frame.shape[-1] == 1:
                ax.imshow(frame.squeeze(-1), cmap='gray')
            else:
                ax.imshow(frame)
            ax.axis('off')
            
    elif modality_y == 'angiography':
        num_views = y_sample.shape[0]
        cols = 4
        rows = int(np.ceil(num_views / cols))
        if rows == 0: rows = 1
        gs_img = gs_main[1].subgridspec(rows, cols, hspace=0.05, wspace=0.05)
        for i in range(num_views):
            r = i // cols
            c = i % cols
            ax = fig.add_subplot(gs_img[r, c])
            tokens = y_sample[i, 0].numpy()
            if np.all(tokens == 0):
                ax.axis('off')
                continue
            pca = PCA(n_components=3)
            pca_features = pca.fit_transform(tokens)
            pca_features = (pca_features - pca_features.min()) / (pca_features.max() - pca_features.min() + 1e-8)
            grid_size = int(np.sqrt(tokens.shape[0]))
            image = pca_features.reshape(grid_size, grid_size, 3)
            ax.imshow(image)
            ax.axis('off')

    plt.tight_layout()
    wandb.log({f"{setting} data/sample": wandb.Image(fig, caption=f"Epoch {epoch}")})
    plt.close(fig)

def log_similarities(feat_x, feat_y, epoch, setting: str, modality_y: str):
    import torch.nn.functional as F
    import plotly.graph_objects as go
    
    feat_x = F.normalize(feat_x, p=2, dim=1)
    feat_y = F.normalize(feat_y, p=2, dim=1)
    sim = (feat_x @ feat_y.T).cpu().detach().numpy()
    
    fig = go.Figure(data=go.Heatmap(
        z=sim,
        colorscale='Viridis',
        hovertemplate='ECG Index: %{y}<br>Modality Y Index: %{x}<br>Similarity: %{z:.4f}<extra></extra>'
    ))
    
    fig.update_layout(
        title=f"Batch Pairwise Cosine Similarities (Epoch {epoch})",
        xaxis_title=f"Modality Y ({modality_y.capitalize()}) Index",
        yaxis_title="ECG Index",
        width=650,
        height=600,
        yaxis=dict(autorange="reversed", scaleanchor="x", scaleratio=1),
        xaxis=dict(constrain="domain")
    )
    
    wandb.log({f"{setting}/similarities": fig})

def train_epoch(model, train_dataloader, val_dataloader, optimizer, clip_criterion, task_cls, device, cfg, clip_weight, task_weight, epoch, scaler, global_step, val_check_interval, best_val_loss, output_dir, scheduler):
    model.train()
    total_train_loss = 0
    total_clip_loss = 0
    total_task_loss = 0
    for batch_idx, batch in tqdm(enumerate(train_dataloader), total=len(train_dataloader), desc=f'Train epoch {epoch}'):
        ecg, paired_modality, task_labels, metadata = prepare_batch(batch, device, cfg.modality_y)
        if isinstance(task_labels, torch.Tensor):
            task_labels = task_labels.to(device)
            if cfg.modality_y == 'angiography':
                task_labels = task_labels.float()
            elif cfg.modality_y == 'echo':
                task_labels = task_labels.long()
            elif cfg.modality_y == 'cmr':
                task_labels = task_labels.float()
        optimizer.zero_grad()
        with autocast():
            feat_x, feat_y, logits = model(ecg, paired_modality, metadata)
            clip_loss, _ = clip_criterion(feat_x, feat_y)
            if cfg.modality_y == 'cmr':
                task_loss = task_cls(logits.view(-1), task_labels.view(-1))
            else:
                task_loss = task_cls(logits, task_labels)
            loss = clip_weight * clip_loss + task_weight * task_loss
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
        scaler.step(optimizer)
        scaler.update()
        
        total_train_loss += loss.item()
        total_clip_loss += clip_loss.item()
        task_loss_val = task_loss.item() if hasattr(task_loss, 'item') else float(task_loss)
        total_task_loss += task_loss_val
        
        if epoch % LOG_EVERY_N_EPOCHS == 0 and batch_idx == 0:
            log_batch(ecg, paired_modality, cfg.modality_y, epoch, setting='Train')
            log_similarities(feat_x, feat_y, epoch, setting='Train', modality_y=cfg.modality_y)
        
        wandb.log({
            "Train/batch_loss": loss.item(),
            "Train/batch_clip_loss": clip_loss.item(),
            "Train/batch_task_loss": task_loss_val,
            "global_step": global_step
        })
        
        global_step += 1
        
        if global_step % val_check_interval == 0:
            avg_val_loss, avg_val_clip, avg_val_task, val_metric = validate_epoch(
                model, val_dataloader, clip_criterion, task_cls,
                device, cfg, clip_weight, task_weight, epoch
            )
            
            logger.info(f"Step {global_step} | Val Loss: {avg_val_loss:.4f} | Val Metric: {val_metric:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
            
            wandb.log({
                "global_step": global_step,
                "Valid/step_loss": avg_val_loss,
                "Valid/step_clip_loss": avg_val_clip,
                "Valid/step_task_loss": avg_val_task,
                "Valid/step_metric": val_metric,
                "lr": scheduler.get_last_lr()[0]
            })
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                ckpt_path = os.path.join(output_dir, f"best_model_{cfg.modality_y}.pth")
                torch.save({
                    'epoch': epoch,
                    'global_step': global_step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'scaler_state_dict': scaler.state_dict(),
                    'best_val_loss': best_val_loss,
                }, ckpt_path)
                logger.info(f"Saved new best model with validation loss {best_val_loss:.4f} to {ckpt_path}")
            
            model.train()

    avg_train_loss = total_train_loss / len(train_dataloader)
    avg_train_clip = total_clip_loss / len(train_dataloader)
    avg_train_task = total_task_loss / len(train_dataloader)
    return avg_train_loss, avg_train_clip, avg_train_task, global_step, best_val_loss

def validate_epoch(model, dataloader, clip_criterion, task_cls, device, cfg, clip_weight, task_weight, epoch):
    model.eval()
    total_val_loss = 0
    total_clip_loss = 0
    total_task_loss = 0
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for batch_idx, batch in  tqdm(enumerate(dataloader), total  =len(dataloader), desc=f'Valid epoch {epoch}'):
            ecg, paired_modality, task_labels, metadata = prepare_batch(batch, device, cfg.modality_y)
            if isinstance(task_labels, torch.Tensor):
                task_labels = task_labels.to(device)
                if cfg.modality_y == 'angiography':
                    task_labels = task_labels.float()
                elif cfg.modality_y == 'echo':
                    task_labels = task_labels.long()
                elif cfg.modality_y == 'cmr':
                    task_labels = task_labels.float()
            
            with autocast():
                feat_x, feat_y, logits = model(ecg, paired_modality, metadata)
                clip_loss, _ = clip_criterion(feat_x, feat_y)
                if cfg.modality_y == 'cmr':
                    task_loss = task_cls(logits.view(-1), task_labels.view(-1))
                else:
                    task_loss = task_cls(logits, task_labels)
                loss = clip_weight * clip_loss + task_weight * task_loss
                
            if logits is not None and task_labels is not None:
                if cfg.modality_y == 'angiography':
                    preds = torch.sigmoid(logits).cpu().numpy()
                    all_preds.extend(preds)
                    all_targets.extend(task_labels.cpu().numpy())
                elif cfg.modality_y == 'echo':
                    preds = torch.argmax(logits, dim=1).cpu().numpy()
                    all_preds.extend(preds)
                    all_targets.extend(task_labels.cpu().numpy())
                elif cfg.modality_y == 'cmr':
                    preds = logits.cpu().numpy()
                    all_preds.extend(preds)
                    all_targets.extend(task_labels.cpu().numpy())
            
            total_val_loss += loss.item()
            total_clip_loss += clip_loss.item()
            task_loss_val = task_loss.item() if hasattr(task_loss, 'item') else float(task_loss)
            total_task_loss += task_loss_val
            
            # Log batch every 5 epochs
            if epoch % LOG_EVERY_N_EPOCHS == 0 and batch_idx == 0:
                log_batch(ecg, paired_modality, cfg.modality_y, epoch, setting='Valid')
                log_similarities(feat_x, feat_y, epoch, setting='Valid', modality_y=cfg.modality_y)
                
    import numpy as np
    val_metric = 0.0
    if len(all_preds) > 0:
        all_targets = np.array(all_targets)
        all_preds = np.array(all_preds)
        try:
            if cfg.modality_y == 'angiography':
                val_metric = roc_auc_score(all_targets, all_preds)
            elif cfg.modality_y == 'echo':
                val_metric = accuracy_score(all_targets, all_preds)
            elif cfg.modality_y == 'cmr':
                from sklearn.metrics import mean_squared_error
                val_metric = -mean_squared_error(all_targets, all_preds)
        except Exception as e:
            logger.warning(f"Failed to compute metric: {e}")
            
    return total_val_loss / len(dataloader), total_clip_loss / len(dataloader), total_task_loss / len(dataloader), val_metric

@hydra.main(version_base=None, config_path="configs", config_name="config")
def train(cfg: DictConfig):
    logger.info(f"Training configuration:\n{OmegaConf.to_yaml(cfg)}")
    
    timestamp = datetime.now().strftime("%d_%m_%Y-%H-%M")
    run_name = f"{cfg.modality_y}_{timestamp}"
    output_dir = os.path.join("checkpoints", run_name)
    os.makedirs(output_dir, exist_ok=True)
    
    wandb.init(
        project="multimodal_clip",
        config=OmegaConf.to_container(cfg, resolve=True),
        name=run_name
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Initialize encoders based on config
    encoder_ecg = ECGEncoder(size=cfg.model.ecg_model_size, embedding_dim=cfg.model.embedding_dim)
    
    if cfg.modality_y == 'angiography':
        encoder_y = AngioEncoder(embedding_dim=cfg.model.embedding_dim)
        dataset_class = ECGAngioDataset
        collate_fn = ECGAngioDataset.collate_fn_
        task_cls = torch.nn.BCEWithLogitsLoss()
        
    elif cfg.modality_y == 'echo':
        encoder_y = EchoEncoder(embedding_dim=cfg.model.embedding_dim)
        dataset_class = ECGEchoDataset
        collate_fn =None
        task_cls = torch.nn.CrossEntropyLoss()
        
    elif cfg.modality_y == 'cmr':
        encoder_y = CMREncoder(embedding_dim=cfg.model.embedding_dim)
        collate_fn = None
        dataset_class = ECGCMRDataset
        task_cls = torch.nn.MSELoss()
    else:
        raise ValueError(f"Unsupported modality_y: {cfg.modality_y}")


    if cfg.model.freeze_y_encoder:
         encoder_y.freeze_encoder()

    model = CLIPModel(ecg_encoder=encoder_ecg,pairing_modality_encoder=encoder_y, embedding_dim=cfg.model.embedding_dim).to(device)
    clip_criterion = CLIPLoss(temperature=cfg.model.temperature).to(device)

    # Dataset and Dataloader
    train_dataset = dataset_class(setting=TrainSetting.TRAIN, num_samples=cfg.train.num_samples)
    val_dataset = dataset_class(setting=TrainSetting.VALID, num_samples=cfg.train.num_samples)
    
    train_dataloader = DataLoader(train_dataset, batch_size=cfg.train.batch_size, shuffle=True, num_workers=cfg.train.num_workers, collate_fn=collate_fn)
    val_dataloader = DataLoader(val_dataset, batch_size=cfg.train.batch_size, shuffle=False, num_workers=cfg.train.num_workers, collate_fn=collate_fn)

    # Optimizer and Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)

    best_val_loss = float('inf')

    clip_weight = cfg.train.get('clip_weight', 1.0)
    task_weight = cfg.train.get('task_weight', 1.0)
    if cfg.modality_y == 'cmr':
        clip_weight = cfg.train.get('clip_weight', 0.0)
        task_weight = cfg.train.get('task_weight', 1.0)

    # Training loop
    scaler = GradScaler()
    global_step = 0
    val_check_interval = cfg.train.get('val_check_interval', 100)
    
    for epoch in range(cfg.train.epochs):
        avg_train_loss, avg_train_clip, avg_train_task, global_step, best_val_loss = train_epoch(
            model, train_dataloader, val_dataloader, optimizer, clip_criterion, task_cls,
            device, cfg, clip_weight, task_weight, epoch, scaler, global_step,
            val_check_interval, best_val_loss, output_dir, scheduler
        )
        
        wandb.log({
            "epoch": epoch,
            "Train/epoch_loss": avg_train_loss,
            "Train/epoch_clip_loss": avg_train_clip,
            "Train/epoch_task_loss": avg_train_task,
        })

    wandb.finish()

if __name__ == "__main__":
    train()
