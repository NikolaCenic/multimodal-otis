import os
from datetime import datetime
import torch
import math
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import hydra
from omegaconf import DictConfig, OmegaConf
import logging
import wandb
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from multimodal_clip.datasets.ecg_labs import ECGLabsDataset, REGRESSION_LABS
from multimodal_clip.datasets.utils import TrainSetting
from multimodal_clip.models.lab_test import LabTestReconstructor
from multimodal_clip.lr_schedule import warmup_cosine_scheduler

LOG_EVERY_N_EPOCHS = 1
logger = logging.getLogger(__name__)


def prepare_batch(batch, device):
    ecg, labs = batch
    return ecg.to(device), labs.to(device)


def compute_losses(preds, targets, criterion, huber_beta=1.0):
    """NaN-masked Huber (smooth L1) loss, averaged over samples.

    Each sample's loss is the mean Huber loss over the labs it has (non-NaN); the total is the
    mean over samples with at least one lab, so every sample weighs equally regardless of how many
    labs it has. Per-lab MSEs (from `criterion`) are returned for logging only.
    Returns (total_loss, {lab_name: mse}).
    """
    per_target = {}
    for i, name in enumerate(REGRESSION_LABS):
        mask = ~torch.isnan(targets[:, i])
        if mask.sum() > 0:
            per_target[name] = criterion(preds[mask, i], targets[mask, i]).detach()

    mask = ~torch.isnan(targets)
    elem_loss = F.smooth_l1_loss(preds.float(), torch.nan_to_num(targets.float()), reduction='none', beta=huber_beta)
    elem_loss = torch.where(mask, elem_loss, torch.zeros_like(elem_loss))
    n_labs = mask.sum(dim=1)
    has_labs = n_labs > 0
    if not has_labs.any():
        return torch.tensor(0.0, device=preds.device), per_target
    per_sample = elem_loss[has_labs].sum(dim=1) / n_labs[has_labs]
    return per_sample.mean(), per_target


def log_dataset_overview(train_dataset, val_dataset):
    """Log a mean±std bar chart and an availability table for all 30 lab targets."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import pandas as pd

    def collect_stats(dataset):
        rows = dataset.samples
        stats = {}
        n = len(rows)
        for lab in REGRESSION_LABS:
            vals = np.array([float(r.get(lab, float('nan'))) for r in rows], dtype=np.float32)
            vals = vals[~np.isnan(vals)]
            vals = vals[vals >= 0]
            stats[lab] = {
                'count': len(vals),
                'pct': 100.0 * len(vals) / n if n > 0 else 0.0,
                'mean': float(vals.mean()) if len(vals) > 0 else 0.0,
                'std':  float(vals.std())  if len(vals) > 1 else 0.0,
            }
        return stats, n

    train_stats, n_train = collect_stats(train_dataset)
    val_stats,   n_val   = collect_stats(val_dataset)

    # --- Mean ± Std bar chart (raw values) ---
    short_names = [lab.split(' (')[0][:30] for lab in REGRESSION_LABS]  # strip fluid suffix for readability
    fig_bars = go.Figure()
    for split_label, stats, color in [('Train', train_stats, 'steelblue'), ('Val', val_stats, 'coral')]:
        means = [stats[lab]['mean'] for lab in REGRESSION_LABS]
        stds  = [stats[lab]['std']  for lab in REGRESSION_LABS]
        fig_bars.add_trace(go.Bar(
            name=split_label,
            x=short_names,
            y=means,
            error_y=dict(type='data', array=stds, visible=True),
            marker_color=color,
            opacity=0.8,
        ))
    fig_bars.update_layout(
        title='Lab Test Distributions — Mean ± Std (raw values)',
        xaxis_title='Lab Test',
        yaxis_title='Value',
        xaxis_tickangle=-45,
        barmode='group',
        height=600,
        width=1600,
    )
    wandb.log({'Data/lab_distributions': fig_bars})

    # --- Availability table ---
    table = wandb.Table(columns=['Lab Test', 'Train n', 'Train %', 'Val n', 'Val %'])
    for lab in REGRESSION_LABS:
        table.add_data(
            lab.split(' (')[0][:40],
            train_stats[lab]['count'],
            f"{train_stats[lab]['pct']:.1f}%",
            val_stats[lab]['count'],
            f"{val_stats[lab]['pct']:.1f}%",
        )
    wandb.log({f'Data/lab_availability (Train n={n_train:,}, Val n={n_val:,})': table})


def log_batch(ecg, targets, preds, epoch, setting):
    import plotly.graph_objects as go

    # ECG strip
    fig = plt.figure(figsize=(24, 10))
    gs = fig.add_gridspec(12, 1, hspace=0)
    ecg_np = ecg[0].cpu().numpy()
    for lead in range(12):
        ax = fig.add_subplot(gs[lead, 0])
        ax.plot(ecg_np[lead], linewidth=2.0)
        ax.set_ylabel(f'L{lead+1}')
        ax.set_yticks([-2.5, 0, 2.5, 5])
        ax.margins(x=0)
        if lead < 11:
            ax.set_xticks([])
    plt.tight_layout()
    wandb.log({f'{setting}/ecg_sample': wandb.Image(fig, caption=f'Epoch {epoch}')})
    plt.close(fig)

    # Scatter: actual vs predicted (normalized) for each lab
    y_t = targets.cpu().numpy()
    y_p = preds.cpu().detach().numpy()
    fig_scatter = go.Figure()
    for i, lab in enumerate(REGRESSION_LABS):
        valid = ~np.isnan(y_t[:, i])
        if valid.sum() == 0:
            continue
        fig_scatter.add_trace(go.Scatter(
            x=y_t[valid, i], y=y_p[valid, i],
            mode='markers', name=lab,
            marker=dict(size=8, opacity=0.7),
            hovertemplate=f'{lab}<br>Actual: %{{x:.3f}}<br>Pred: %{{y:.3f}}<extra></extra>',
        ))
    all_vals = np.concatenate([y_t.ravel(), y_p.ravel()])
    all_vals = all_vals[~np.isnan(all_vals)]
    if len(all_vals):
        lo, hi = all_vals.min(), all_vals.max()
        fig_scatter.add_trace(go.Scatter(
            x=[lo, hi], y=[lo, hi], mode='lines',
            name='y=x', line=dict(color='black', dash='dash'),
        ))
    fig_scatter.update_layout(
        title=f'Lab Reconstruction — {setting} Epoch {epoch}',
        xaxis_title='Actual (normalized)', yaxis_title='Predicted (normalized)',
        width=900, height=800,
    )
    wandb.log({f'{setting}/labs_scatter': fig_scatter})


def run_epoch(model, dataloader, criterion, optimizer, scheduler, scaler, device, epoch, is_train, cfg):
    model.train() if is_train else model.eval()
    setting = 'Train' if is_train else 'Valid'

    total_loss = 0.0
    per_target_sums = {n: 0.0 for n in REGRESSION_LABS}
    per_target_counts = {n: 0 for n in REGRESSION_LABS}
    steps = 0

    # Accumulate full predictions + targets for MAE / R² (val only)
    all_preds   = [] if not is_train else None
    all_targets = [] if not is_train else None

    accumulate_steps = cfg.train.get('accumulate_steps', 1)
    huber_beta = cfg.train.get('huber_beta', 1.0)
    grad_clip = cfg.train.get('grad_clip', 5.0)

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f'{setting} epoch {epoch}')
        for batch_idx, batch in pbar:
            ecg, labs = prepare_batch(batch, device)

            with autocast():
                preds = model(ecg)
                loss, per_target = compute_losses(preds, labs, criterion, huber_beta)

            if loss == 0.0:
                continue

            grad_norm = None
            if is_train:
                scaled_loss = loss / accumulate_steps
                scaler.scale(scaled_loss).backward()
                if (batch_idx + 1) % accumulate_steps == 0 or (batch_idx + 1) == len(dataloader):
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip).item()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()
            else:
                all_preds.append(preds.float().cpu())
                all_targets.append(labs.float().cpu())

            loss_val = loss.item()
            step_key = 'train_step' if is_train else 'valid_step'
            batch_log = {
                step_key: epoch * len(dataloader) + batch_idx,
                f'{setting}/batch_loss': loss_val,
            }
            if grad_norm is not None:
                batch_log['Train/grad_norm'] = grad_norm
                batch_log['Train/lr'] = optimizer.param_groups[0]['lr']
            for name, l in per_target.items():
                batch_log[f'Batch/{setting}/PerLab/{name}'] = l.item()
            wandb.log(batch_log)

            total_loss += loss_val
            steps += 1
            pbar.set_postfix(loss=f'{loss_val:.4f}', avg=f'{total_loss / steps:.4f}')
            for name, l in per_target.items():
                per_target_sums[name] += l.item()
                per_target_counts[name] += 1

            if epoch % LOG_EVERY_N_EPOCHS == 0 and batch_idx == 0:
                log_batch(ecg, labs, preds, epoch, setting)

    avg_loss = total_loss / steps if steps > 0 else 0.0
    per_target_mse = {
        n: per_target_sums[n] / per_target_counts[n]
        for n in REGRESSION_LABS if per_target_counts[n] > 0
    }

    # Compute MAE and R² per target on validation
    per_target_mae = {}
    per_target_r2  = {}
    if not is_train and all_preds:
        P = torch.cat(all_preds,   dim=0).numpy()   # (N, 30)
        T = torch.cat(all_targets, dim=0).numpy()   # (N, 30)
        for i, name in enumerate(REGRESSION_LABS):
            mask = ~np.isnan(T[:, i])
            if mask.sum() < 2:
                continue
            t, p = T[mask, i], P[mask, i]
            per_target_mae[name] = float(np.abs(t - p).mean())
            ss_res = ((t - p) ** 2).sum()
            ss_tot = ((t - t.mean()) ** 2).sum()
            per_target_r2[name] = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    return avg_loss, per_target_mse, per_target_mae, per_target_r2


def save_checkpoints(output_dir, prefix, suffix, model, state):
    """Save {prefix}_model_lab_reconstructor{suffix}.pth (full training state) and
    {prefix}_ecg_encoder{suffix}.pth, replacing older files with the same prefix."""
    for f in os.listdir(output_dir):
        if f.startswith(f'{prefix}_') and f.endswith('.pth'):
            os.remove(os.path.join(output_dir, f))
    ckpt_path = os.path.join(output_dir, f'{prefix}_model_lab_reconstructor{suffix}.pth')
    ecg_path = os.path.join(output_dir, f'{prefix}_ecg_encoder{suffix}.pth')
    torch.save(state, ckpt_path)
    torch.save(model.ecg_encoder.state_dict(), ecg_path)
    return ckpt_path, ecg_path


def build_optimizer(model, cfg):
    """AdamW over all trainable params (encoder and head) with cfg.train.lr and cfg.train.weight_decay."""
    params = [p for p in model.parameters() if p.requires_grad]
    return optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)


def count_trainable_parameters(module):
    """Return (trainable_params, total_params) for a PyTorch module."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return trainable, total


def log_trainable_parameters(model):
    """Plot and log trainable parameter counts for the ECG encoder, regression head and total model."""
    import plotly.graph_objects as go

    components = [
        ('ECG Encoder', model.ecg_encoder),
        ('Regression Head', model.head),
        ('Total Model', model),
    ]
    counts = [count_trainable_parameters(m) for _, m in components]
    labels = [name for name, _ in components]
    trainable_counts = [t for t, _ in counts]
    total_counts = [n for _, n in counts]

    fig = go.Figure(data=[
        go.Bar(
            x=labels,
            y=trainable_counts,
            text=[f'{v:,}' for v in trainable_counts],
            textposition='auto',
            customdata=total_counts,
            hovertemplate='%{x}<br>Trainable: %{y:,}<br>Total: %{customdata:,}<extra></extra>',
        )
    ])
    fig.update_layout(
        title='Trainable Parameters (ECG Encoder, Regression Head, Total)',
        xaxis_title='Component',
        yaxis_title='Number of Trainable Parameters',
    )

    logger.info(' | '.join(f'{name}: {t:,} / {n:,}' for name, (t, n) in zip(labels, counts)))
    wandb.log({
        'Parameters/trainable_parameters': fig,
        'Parameters/ecg_trainable': trainable_counts[0],
        'Parameters/head_trainable': trainable_counts[1],
        'Parameters/total_trainable': trainable_counts[2],
    })


def generate_run_id(length=6):
    """Random lowercase id for the run name. Uses OS entropy, so it differs between runs even
    with the same seed; call it before set_seed anyway."""
    import secrets
    import string
    return ''.join(secrets.choice(string.ascii_lowercase) for _ in range(length))


@hydra.main(version_base=None, config_path='configs', config_name='reconstruct_config')
def train(cfg: DictConfig):
    run_id = generate_run_id()  # before any seeding
    logger.info(f'Training configuration:\n{OmegaConf.to_yaml(cfg)}')

    timestamp = datetime.now().strftime('%d_%m_%Y-%H-%M')
    run_name = f'lab_{run_id}_{timestamp}'
    output_dir = os.path.join('checkpoints', f'lab_reconstruct_{run_id}_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)

    wandb.init(
        project='multimodal_clip',
        config=OmegaConf.to_container(cfg, resolve=True),
        name=run_name,
    )
    wandb.define_metric('epoch')
    wandb.define_metric('train_step')
    wandb.define_metric('valid_step')
    # per-batch losses live in the Train/Valid sections but are stepped per batch (defined before the globs)
    wandb.define_metric('Train/batch_loss', step_metric='train_step')
    wandb.define_metric('Valid/batch_loss', step_metric='valid_step')
    for m in ('grad_norm', 'lr_head', 'lr_encoder_top'):
        wandb.define_metric(f'Train/{m}', step_metric='train_step')
    wandb.define_metric('Train/*', step_metric='epoch')
    wandb.define_metric('Valid/*', step_metric='epoch')
    wandb.define_metric('PerLab/*', step_metric='epoch')
    wandb.define_metric('Batch/Train/*', step_metric='train_step')
    wandb.define_metric('Batch/Valid/*', step_metric='valid_step')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Device: {device}')

    model = LabTestReconstructor(
        ecg_model_size=cfg.model.ecg_model_size,
        embedding_dim=cfg.model.embedding_dim,
    ).to(device)
    log_trainable_parameters(model)

    criterion = nn.MSELoss()
    scaler = GradScaler()

    train_dataset = ECGLabsDataset(setting=TrainSetting.TRAIN, num_samples=cfg.train.num_samples)
    val_dataset   = ECGLabsDataset(setting=TrainSetting.VALID, num_samples=cfg.train.num_samples)

    log_dataset_overview(train_dataset, val_dataset)

    train_loader = DataLoader(train_dataset, batch_size=cfg.train.batch_size, shuffle=True,  num_workers=cfg.train.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=cfg.train.batch_size, shuffle=False, num_workers=cfg.train.num_workers, pin_memory=True)

    optimizer = build_optimizer(model, cfg)
    steps_per_epoch = math.ceil(len(train_loader) / cfg.train.get('accumulate_steps', 1))
    scheduler = warmup_cosine_scheduler(optimizer, steps_per_epoch * cfg.train.epochs, cfg.train.get('warmup_ratio', 0.1))

    best_val_r2 = -float('inf')

    for epoch in range(cfg.train.epochs):
        train_loss, train_mse, _,       _      = run_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, device, epoch, is_train=True,  cfg=cfg)
        val_loss,   val_mse,   val_mae, val_r2 = run_epoch(model, val_loader,   criterion, None,      None,      scaler, device, epoch, is_train=False, cfg=cfg)

        current_lr = optimizer.param_groups[0]['lr']

        mean_r2 = float(np.mean(list(val_r2.values()))) if val_r2 else -float('inf')

        logger.info(
            f'Epoch {epoch:3d} | Train loss {train_loss:.4f} | Val loss {val_loss:.4f} | Val mean-R² {mean_r2:.4f} | LR {current_lr:.2e}'
        )

        log_dict = {
            'epoch': epoch,
            'Train/epoch_loss': train_loss,
            'Valid/epoch_loss': val_loss,
            'Valid/mean_R2': mean_r2,
            'lr_head': current_lr,
        }
        for name, v in train_mse.items():
            log_dict[f'PerLab/Train/MSE/{name}'] = v
        for name, v in val_mse.items():
            log_dict[f'PerLab/Valid/MSE/{name}'] = v
        for name, v in val_mae.items():
            log_dict[f'PerLab/Valid/MAE/{name}'] = v
        for name, v in val_r2.items():
            log_dict[f'PerLab/Valid/R2/{name}'] = v
        wandb.log(log_dict)

        def training_state():
            return {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'val_loss': val_loss,
                'val_mean_r2': mean_r2,
                'best_val_mean_r2': best_val_r2,
                'val_r2': val_r2,
            }

        if mean_r2 > best_val_r2:
            best_val_r2 = mean_r2
            ckpt_path, ecg_path = save_checkpoints(output_dir, 'best', f'_ep{epoch:03d}_r2{mean_r2:.4f}',
                                                   model, training_state())
            logger.info(f'  → Saved best checkpoint (epoch {epoch}, mean R² {best_val_r2:.4f}) → {ckpt_path}, {ecg_path}')

        # last model: overwritten every epoch
        save_checkpoints(output_dir, 'last', '', model, training_state())

    wandb.finish()


if __name__ == '__main__':
    train()
