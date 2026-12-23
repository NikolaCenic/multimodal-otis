import os
from datetime import datetime
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import hydra
from omegaconf import DictConfig, OmegaConf
import logging
import wandb
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.decomposition import PCA

from datasets.ecg_angio import ECGAngioDataset
from datasets.ecg_echo import ECGEchoCLIPDataset, ECGLVEFDataset
from datasets.ecg_cmr import ECGCMRDataset
from datasets.ecg_cxr import ECGCXRCLIPDataset, ECGCXRLabelsDataset, PROBE_LABELS as CXR_PROBE_LABELS
from functools import partial
from datasets.utils import TrainSetting
import numpy as np
from tqdm import tqdm

from multimodal_clip.models.models import ECGEncoder, AngioEncoder, EchoEncoder, CMREncoder, CXREncoder, CLIPModel
from multimodal_clip.lr_schedule import warmup_cosine_scheduler
from loss import CLIPLoss
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
LOG_EVERY_N_EPOCHS = 10
logger = logging.getLogger(__name__)
def prepare_batch(batch, device, pairing_modality, include_y=True):
    if pairing_modality == 'cmr':
        paired_modality = batch['cmr'] if include_y else None
        task_labels = batch.get('label')
        del batch['cmr']
        if 'label' in batch:
            del batch['label']
        
    elif pairing_modality == 'echo':
        if include_y:
            paired_modality = batch['echo']
            del batch['echo']
        else:
            paired_modality = None
        task_labels = batch.get('lvef_class')
        if 'lvef_class' in batch:
            del batch['lvef_class']
        
    elif pairing_modality == 'angiography':
        paired_modality = batch['angio'] if include_y else None
        task_labels = batch.get('stenosis_targets')
        del batch['angio']
        if 'stenosis_targets' in batch:
            del batch['stenosis_targets']

    elif pairing_modality == 'cxr':
        paired_modality = batch.pop('cxr', None) if include_y else None
        batch.pop('cxr', None)
        task_labels = batch.pop('chexpert', None)
    ecg = batch['ecg'].to(device).float()
    del batch['ecg']
    if include_y and paired_modality is not None:
        paired_modality = paired_modality.to(device).float()

    return ecg, paired_modality, task_labels, batch

def prepare_task_labels(task_labels, device, modality_y):
    """Move task labels to device with the dtype expected by the task loss."""
    if not isinstance(task_labels, torch.Tensor):
        return task_labels
    task_labels = task_labels.to(device)
    if modality_y in ('angiography', 'cmr', 'cxr'):
        return task_labels.float()
    if modality_y == 'echo':
        return task_labels.long()
    return task_labels

def masked_bce_with_logits(logits, targets):
    """Multi-label BCE ignoring NaN targets (uncertain CheXpert labels)."""
    mask = ~torch.isnan(targets)
    if not mask.any():
        return logits.sum() * 0.0
    return torch.nn.functional.binary_cross_entropy_with_logits(logits[mask].float(), targets[mask])

def masked_per_label_auroc(targets_np, preds_np):
    """ROC-AUC per label, ignoring NaN targets; None for a label with a single class."""
    aucs = []
    for j in range(targets_np.shape[1]):
        valid = ~np.isnan(targets_np[:, j])
        y = targets_np[valid, j]
        aucs.append(float(roc_auc_score(y, preds_np[valid, j])) if len(np.unique(y)) >= 2 else None)
    return aucs

def masked_macro_auroc(targets_np, preds_np):
    """Macro ROC-AUC over labels, ignoring NaN targets and labels with a single class."""
    aucs = [a for a in masked_per_label_auroc(targets_np, preds_np) if a is not None]
    return float(np.mean(aucs)) if aucs else None

def compute_per_label_metric(all_targets, all_preds, modality_y):
    """{label: ROC-AUC} for multi-label CXR probe targets; empty dict for other modalities."""
    if modality_y != 'cxr' or len(all_preds) == 0:
        return {}
    aucs = masked_per_label_auroc(np.array(all_targets), np.array(all_preds))
    return {label: auc for label, auc in zip(CXR_PROBE_LABELS, aucs) if auc is not None}

def compute_task_loss(task_cls, logits, task_labels, modality_y):
    """Compute modality-specific task loss."""
    if modality_y == 'cxr':
        return masked_bce_with_logits(logits, task_labels)
    if modality_y == 'cmr':
        return task_cls(logits.view(-1), task_labels.view(-1))
    return task_cls(logits, task_labels)

def collect_task_predictions(logits, task_labels, modality_y, all_preds, all_targets):
    """Append detached predictions and targets for validation metric calculation."""
    if logits is None or task_labels is None:
        return
    if modality_y in ('angiography', 'cxr'):
        preds = torch.sigmoid(logits.float()).cpu().numpy()
    elif modality_y == 'echo':
        preds = torch.argmax(logits, dim=1).cpu().numpy()
    elif modality_y == 'cmr':
        preds = logits.cpu().numpy()
    else:
        return
    all_preds.extend(preds)
    all_targets.extend(task_labels.cpu().numpy())

def compute_task_metric(all_targets, all_preds, modality_y):
    """Compute validation metric where higher is always better (negated MSE for CMR)."""
    if len(all_preds) == 0:
        return None
    targets_np = np.array(all_targets)
    preds_np = np.array(all_preds)
    try:
        if modality_y == 'angiography':
            return float(roc_auc_score(targets_np, preds_np, average='macro'))
        if modality_y == 'echo':
            return float(balanced_accuracy_score(targets_np, preds_np))
        if modality_y == 'cxr':
            return masked_macro_auroc(targets_np, preds_np)
        if modality_y == 'cmr':
            from sklearn.metrics import mean_squared_error
            return float(-mean_squared_error(targets_np, preds_np))
    except Exception as e:
        logger.warning(f"Failed to compute metric: {e}")
    return None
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
    wandb.log({f"{setting}/data sample": wandb.Image(fig, caption=f"Epoch {epoch}"), "epoch": epoch})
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
    
    wandb.log({f"{setting}/similarities": fig, "epoch": epoch})

def train_clip_epoch(
    model,
    train_dataloader,
    optimizer,
    clip_criterion,
    task_cls,
    device,
    cfg,
    clip_weight,
    task_weight,
    epoch,
    scaler,
    global_step,
    scheduler,
):
    model.train()
    total_loss = 0.0
    total_clip_loss = 0.0
    total_task_loss = 0.0
    for batch_idx, batch in tqdm(enumerate(train_dataloader), total=len(train_dataloader), desc=f'Train epoch {epoch}'):
        ecg, paired_modality, task_labels, metadata = prepare_batch(batch, device, cfg.modality_y)
        task_labels = prepare_task_labels(task_labels, device, cfg.modality_y)

        optimizer.zero_grad()
        with autocast():
            feat_x, feat_y, logits = model(ecg, paired_modality, metadata)
            clip_loss, _ = clip_criterion(feat_x, feat_y)
            if logits is not None and task_labels is not None:
                task_loss = compute_task_loss(task_cls, logits, task_labels, cfg.modality_y)
                loss = clip_weight * clip_loss + task_weight * task_loss
            else:
                task_loss = torch.tensor(0.0, device=device)
                loss = clip_weight * clip_loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        task_loss_val = task_loss.item() if hasattr(task_loss, 'item') else float(task_loss)
        total_loss += loss.item()
        total_clip_loss += clip_loss.item()
        total_task_loss += task_loss_val

        if batch_idx == 0:
            if epoch == 0:
                log_batch(ecg, paired_modality, cfg.modality_y, epoch, setting='Train')
            log_similarities(feat_x, feat_y, epoch, setting='Train', modality_y=cfg.modality_y)

        wandb.log({
            "Train/batch_loss": loss.item(),
            "Train/batch_clip_loss": clip_loss.item(),
            "Train/lr_clip": optimizer.param_groups[0]["lr"],
            "Train/batch_task_loss": task_loss_val,
            "global_step": global_step,
        })
        global_step += 1

    n_batches = len(train_dataloader)
    return total_loss / n_batches, total_clip_loss / n_batches, total_task_loss / n_batches, global_step

@torch.no_grad()
def extract_ecg_features(model, dataloader, device, modality_y, desc):
    """Extract frozen ECG encoder features and task labels once per epoch for online linear probing."""
    model.eval()
    all_feats = []
    all_labels = []
    for batch in tqdm(dataloader, total=len(dataloader), desc=desc):
        ecg, _, task_labels, _ = prepare_batch(batch, device, modality_y, include_y=False)
        with autocast():
            feat_x = model.ecg_encoder(ecg)
        all_feats.append(feat_x.float().cpu())
        if isinstance(task_labels, torch.Tensor):
            all_labels.append(task_labels.cpu())
    feats = torch.cat(all_feats, dim=0)
    labels = torch.cat(all_labels, dim=0) if all_labels else None
    return feats, labels

def _probe_logits(probe_head, feats):
    logits = probe_head(feats)
    if logits.shape[-1] == 1:
        logits = logits.squeeze(-1)
    return logits

def validate_clip_epoch(model, dataloader, clip_criterion, task_cls, device, cfg, clip_weight, task_weight, epoch):
    model.eval()
    total_val_loss = 0.0
    total_clip_loss = 0.0
    total_task_loss = 0.0
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for batch_idx, batch in tqdm(enumerate(dataloader), total=len(dataloader), desc=f'Valid epoch {epoch}'):
            ecg, paired_modality, task_labels, metadata = prepare_batch(batch, device, cfg.modality_y)
            task_labels = prepare_task_labels(task_labels, device, cfg.modality_y)
            with autocast():
                feat_x, feat_y, logits = model(ecg, paired_modality, metadata)
                clip_loss, _ = clip_criterion(feat_x, feat_y)
                if logits is not None and task_labels is not None:
                    task_loss = compute_task_loss(task_cls, logits, task_labels, cfg.modality_y)
                    loss = clip_weight * clip_loss + task_weight * task_loss
                else:
                    task_loss = torch.tensor(0.0, device=device)
                    loss = clip_weight * clip_loss

            collect_task_predictions(logits, task_labels, cfg.modality_y, all_preds, all_targets)
            task_loss_val = task_loss.item() if hasattr(task_loss, 'item') else float(task_loss)
            total_val_loss += loss.item()
            total_clip_loss += clip_loss.item()
            total_task_loss += task_loss_val
            if batch_idx == 0:
                if epoch == 0:
                    log_batch(ecg, paired_modality, cfg.modality_y, epoch, setting='Valid')
                log_similarities(feat_x, feat_y, epoch, setting='Valid', modality_y=cfg.modality_y)

    val_metric = compute_task_metric(all_targets, all_preds, cfg.modality_y)
    n_batches = len(dataloader)
    return total_val_loss / n_batches, total_clip_loss / n_batches, total_task_loss / n_batches, val_metric

@torch.no_grad()
def validate_probe_epoch(probe_head, feature_dataloader, task_cls, device, cfg):
    probe_head.eval()
    total_task_loss = 0.0
    all_preds = []
    all_targets = []
    for feats, task_labels in feature_dataloader:
        feats = feats.to(device)
        task_labels = prepare_task_labels(task_labels, device, cfg.modality_y)

        logits = _probe_logits(probe_head, feats)
        task_loss = compute_task_loss(task_cls, logits, task_labels, cfg.modality_y)

        collect_task_predictions(logits, task_labels, cfg.modality_y, all_preds, all_targets)
        task_loss_val = task_loss.item() if hasattr(task_loss, 'item') else float(task_loss)
        total_task_loss += task_loss_val

    val_metric = compute_task_metric(all_targets, all_preds, cfg.modality_y)
    per_label = compute_per_label_metric(all_targets, all_preds, cfg.modality_y)
    return total_task_loss / len(feature_dataloader), val_metric, per_label

# Online linear probe: trained from scratch at every evaluation on frozen, standardized ECG features.
PROBE_BATCH_SIZE = 1024
PROBE_NUM_VALIDATIONS = 10  # validation points per probe fit (the best one is kept)


def reset_probe(probe_head):
    for m in probe_head.modules():
        if hasattr(m, 'reset_parameters'):
            m.reset_parameters()


def fold_standardization(probe_state, mean, std):
    """Probe trained on (x - mean) / std  ->  equivalent probe on raw x, so the saved probe takes raw features."""
    w, b = probe_state['weight'], probe_state['bias']
    mean, std = mean.to(w.device), std.to(w.device)
    return {'weight': w / std, 'bias': b - (w * (mean / std)).sum(dim=1)}


def probe_loss_fn(task_cls, train_labels, num_classes, device):
    """Class-balanced cross-entropy for single-label classification (metric is balanced accuracy)."""
    if isinstance(task_cls, torch.nn.CrossEntropyLoss):
        counts = torch.bincount(train_labels.long().view(-1), minlength=num_classes).float()
        weight = counts.sum() / (num_classes * counts.clamp(min=1))
        return torch.nn.CrossEntropyLoss(weight=weight.to(device))
    return task_cls


def run_online_probe_eval(
    model,
    train_dataloader,
    val_dataloader,
    task_cls,
    device,
    cfg,
    outer_epoch,
    probe_steps,
    probe_lr,
    metric_name,
):
    """Extract ECG features once, then fit a freshly initialized linear probe for probe_steps steps.

    Features are standardized with train-set statistics (folded back into the returned probe state, so
    it applies to raw features). The probe is validated PROBE_NUM_VALIDATIONS times during the fit and
    the best validation point is returned.
    """
    if not probe_steps or probe_steps <= 0:
        return None, None, None

    train_feats, train_labels = extract_ecg_features(
        model, train_dataloader, device, cfg.modality_y,
        desc=f"Online Eval (Epoch {outer_epoch}) Extract Train ECG",
    )
    val_feats, val_labels = extract_ecg_features(
        model, val_dataloader, device, cfg.modality_y,
        desc=f"Online Eval (Epoch {outer_epoch}) Extract Valid ECG",
    )
    if train_labels is None or val_labels is None:
        logger.warning("Skipping online probe eval because task labels are missing.")
        return None, None, None

    mean = train_feats.mean(dim=0)
    std = train_feats.std(dim=0).clamp(min=1e-6)
    train_feats = (train_feats - mean) / std
    val_feats = (val_feats - mean) / std

    train_feat_loader = DataLoader(
        TensorDataset(train_feats, train_labels),
        batch_size=min(PROBE_BATCH_SIZE, len(train_feats)),
        shuffle=True,
        drop_last=len(train_feats) > PROBE_BATCH_SIZE,
    )
    val_feat_loader = DataLoader(
        TensorDataset(val_feats, val_labels),
        batch_size=PROBE_BATCH_SIZE,
        shuffle=False,
    )

    probe = model.ecg_probe
    reset_probe(probe)
    loss_fn = probe_loss_fn(task_cls, train_labels, probe.out_features, device)
    optimizer_probe = optim.AdamW(probe.parameters(), lr=probe_lr, weight_decay=cfg.train.weight_decay)
    scheduler_probe = optim.lr_scheduler.CosineAnnealingLR(optimizer_probe, T_max=probe_steps)
    validate_every = max(1, probe_steps // PROBE_NUM_VALIDATIONS)

    best_metric = -float('inf')
    best_state = None
    best_per_label = {}
    last_val_loss, last_val_metric, last_per_label, last_state = 0.0, None, {}, None
    running_loss, running_n = 0.0, 0
    batches = iter(train_feat_loader)

    for step in range(1, probe_steps + 1):
        try:
            feats, task_labels = next(batches)
        except StopIteration:
            batches = iter(train_feat_loader)
            feats, task_labels = next(batches)
        probe.train()
        feats = feats.to(device)
        task_labels = prepare_task_labels(task_labels, device, cfg.modality_y)
        optimizer_probe.zero_grad()
        loss = compute_task_loss(loss_fn, _probe_logits(probe, feats), task_labels, cfg.modality_y)
        loss.backward()
        optimizer_probe.step()
        scheduler_probe.step()
        running_loss += loss.item()
        running_n += 1

        if step % validate_every != 0 and step != probe_steps:
            continue
        val_loss, val_metric, per_label = validate_probe_epoch(probe, val_feat_loader, loss_fn, device, cfg)
        state = {k: v.detach().clone() for k, v in probe.state_dict().items()}
        last_val_loss, last_val_metric, last_per_label, last_state = val_loss, val_metric, per_label, state
        if val_metric is not None and val_metric > best_metric:
            best_metric, best_state, best_per_label = val_metric, state, per_label

        probe_log = {
            "probe_step": outer_epoch * PROBE_NUM_VALIDATIONS + min(step // validate_every, PROBE_NUM_VALIDATIONS) - 1,
            "Online Eval/Train_loss": running_loss / running_n,
            "Online Eval/Valid_loss": val_loss,
            "Online Eval/lr_probe": scheduler_probe.get_last_lr()[0],
        }
        if val_metric is not None:
            probe_log[f"Online Eval/Valid_{metric_name}"] = -val_metric if metric_name == "MSE" else val_metric
        for label, value in per_label.items():
            probe_log[f"Online Eval/Valid_{metric_name}/{label}"] = value
        wandb.log(probe_log)
        running_loss, running_n = 0.0, 0

    if best_state is None:
        best_metric, best_state, best_per_label = last_val_metric, last_state, last_per_label
    if best_per_label:
        wandb.log({"epoch": outer_epoch,
                   **{f"Online Eval/Epoch_Best_{metric_name}/{label}": v for label, v in best_per_label.items()}})
        logger.info(f"Epoch {outer_epoch} | Online probe {metric_name} per label: "
                    + ", ".join(f"{label} {v:.4f}" for label, v in best_per_label.items()))
    best_state = {k: v.cpu() for k, v in fold_standardization(best_state, mean, std).items()}
    return best_metric, last_val_loss, best_state


def count_trainable_parameters(module):
    """Return (trainable_params, total_params) for a PyTorch module."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return trainable, total

def log_trainable_parameters(model, modality_y):
    """Plot and log trainable parameter counts for ECG encoder, modality Y encoder, and total model."""
    import plotly.graph_objects as go

    ecg_trainable, ecg_total = count_trainable_parameters(model.ecg_encoder)
    y_trainable, y_total = count_trainable_parameters(model.pairing_modality_encoder)
    total_trainable, total_params = count_trainable_parameters(model)

    labels = ["ECG Encoder", f"{modality_y.capitalize()} Encoder", "Total Model"]
    trainable_counts = [ecg_trainable, y_trainable, total_trainable]
    total_counts = [ecg_total, y_total, total_params]

    fig = go.Figure(data=[
        go.Bar(
            x=labels,
            y=trainable_counts,
            text=[f"{v:,}" for v in trainable_counts],
            textposition="auto",
            customdata=total_counts,
            hovertemplate="%{x}<br>Trainable: %{y:,}<br>Total: %{customdata:,}<extra></extra>",
        )
    ])
    fig.update_layout(
        title=f"Trainable Parameters (ECG, {modality_y.capitalize()}, Total)",
        xaxis_title="Component",
        yaxis_title="Number of Trainable Parameters",
    )

    logger.info(
        f"Trainable parameters | ECG: {ecg_trainable:,} / {ecg_total:,} | "
        f"{modality_y.capitalize()}: {y_trainable:,} / {y_total:,} | "
        f"Total: {total_trainable:,} / {total_params:,}"
    )

    wandb.log({
        "Parameters/trainable_parameters": fig,
        "Parameters/ecg_trainable": ecg_trainable,
        f"Parameters/{modality_y}_trainable": y_trainable,
        "Parameters/total_trainable": total_trainable,
    })

def save_checkpoints(output_dir, prefix, suffix, model, modality_y, state):
    """Save the full training state plus standalone ECG / modality-Y encoder state dicts.

    Files: {prefix}_model_{modality_y}{suffix}.pth, {prefix}_ecg_encoder{suffix}.pth,
    {prefix}_{modality_y}_encoder{suffix}.pth. Older files with the same prefix are removed first,
    so the directory holds exactly one 'best' and one 'last' set.
    """
    for f in os.listdir(output_dir):
        if f.startswith(f"{prefix}_") and f.endswith(".pth"):
            os.remove(os.path.join(output_dir, f))
    paths = (
        os.path.join(output_dir, f"{prefix}_model_{modality_y}{suffix}.pth"),
        os.path.join(output_dir, f"{prefix}_ecg_encoder{suffix}.pth"),
        os.path.join(output_dir, f"{prefix}_{modality_y}_encoder{suffix}.pth"),
    )
    torch.save(state, paths[0])
    torch.save(model.ecg_encoder.state_dict(), paths[1])
    torch.save(model.pairing_modality_encoder.state_dict(), paths[2])
    return paths

def log_dataset_distributions(train_dataset, val_dataset, modality_y):
    import plotly.graph_objects as go
    
    def get_labels(dataset, modality_y):
        if modality_y == 'angiography':
            return [s['target'] for s in dataset.samples]
        elif modality_y == 'echo':
            return [s['lvef_class'] for s in dataset.samples]
        elif modality_y == 'cmr':
            return dataset.labels.numpy() if dataset.labels is not None else []
        elif modality_y == 'cxr':
            return dataset.label_matrix().numpy()
        return []

    train_labels = get_labels(train_dataset, modality_y)
    val_labels = get_labels(val_dataset, modality_y)
    
    if len(train_labels) == 0:
        return

    log_dict = {}

    if modality_y in ['angiography', 'echo']:
        # Pie plots
        def create_pie(labels, title):
            unique, counts = np.unique(labels, return_counts=True)
            fig = go.Figure(data=[go.Pie(labels=unique, values=counts, hole=.3)])
            fig.update_layout(title_text=title)
            return fig
            
        log_dict["Data Distribution/Train"] = create_pie(train_labels, 'Train Distribution')
        log_dict["Data Distribution/Valid"] = create_pie(val_labels, 'Val Distribution')
        
    elif modality_y == 'cmr':
        # Histogram
        def create_hist(labels, title, color):
            fig = go.Figure(data=[go.Histogram(x=labels, marker_color=color, nbinsx=30)])
            fig.update_layout(title_text=title, xaxis_title="Label", yaxis_title="Count")
            return fig
            
        log_dict["Data Distribution/Train"] = create_hist(train_labels, 'Train Distribution', 'blue')
        log_dict["Data Distribution/Valid"] = create_hist(val_labels, 'Val Distribution', 'orange')

    elif modality_y == 'cxr':
        # Positive prevalence per CheXpert probe label (uncertain labels excluded)
        names = train_dataset.labels
        fig = go.Figure()
        for split_name, labels in (('Train', train_labels), ('Valid', val_labels)):
            prevalence = 100 * np.nanmean(labels, axis=0)
            fig.add_trace(go.Bar(x=names, y=prevalence, name=split_name))
        fig.update_layout(title_text='CheXpert positive prevalence (%)', barmode='group')
        log_dict["Data Distribution/CheXpert"] = fig
        
    wandb.log(log_dict)

batch_sizes = {'unfrozen_encoder':
                    {'angiography':96,
                    'echo':24,
                    'cmr':'TODO',
                    'cxr':32},
               'frozen_encoder':
                    {'angiography':96,
                    'echo':128,
                    'cmr':'TODO',
                    'cxr':128}}
               
import random

# Default number of training epochs per modality, used when train.epochs is not set.
epochs_defaults = {'angiography': 150,
                   'echo': 100,
                   'cxr': 20}

# How often (in epochs) to run validation + online linear probe + checkpointing,
# used when train.eval_every_n_epochs is not set. The last epoch is always evaluated.
eval_every_n_epochs_defaults = {'echo': 5,
                                'angiography': 4,
                                'cmr': 1,
                                'cxr': 1}


def generate_run_id(length=6):
    """Random lowercase id for the run name. Uses OS entropy, so it differs between runs even
    with the same seed; call it before set_seed anyway."""
    import secrets
    import string
    return ''.join(secrets.choice(string.ascii_lowercase) for _ in range(length))

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

@hydra.main(version_base=None, config_path="configs", config_name="config")
def train(cfg: DictConfig):
    seed = cfg.train.get('seed', 42)
    run_id = generate_run_id()  # before seeding
    set_seed(seed)
    
    logger.info(f"Training configuration:\n{OmegaConf.to_yaml(cfg)}")
    if cfg.train.batch_size is None:
        cfg.train.batch_size = batch_sizes['frozen_encoder' if cfg.model.freeze_y_encoder else 'unfrozen_encoder'][cfg.modality_y]
    if cfg.train.epochs is None:
        cfg.train.epochs = epochs_defaults[cfg.modality_y]
    timestamp = datetime.now().strftime("%d_%m_%Y-%H-%M")
    run_name = f"{cfg.modality_y}_{run_id}_{timestamp}"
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
        eval_dataset_class = ECGAngioDataset
        collate_fn = ECGAngioDataset.collate_fn_
        eval_collate_fn = ECGAngioDataset.collate_fn_
        task_cls = torch.nn.BCEWithLogitsLoss()
        probe_out_dim = 11
        metric_name = "ROC-AUC"
        task_weight = cfg.train.get('task_weight', 0)

    elif cfg.modality_y == 'echo':
        
        encoder_y = EchoEncoder(embedding_dim=cfg.model.embedding_dim)
        dataset_class = ECGEchoCLIPDataset
        eval_dataset_class = ECGLVEFDataset
        collate_fn =ECGEchoCLIPDataset.collate_fn_
        eval_collate_fn = None
        task_cls = torch.nn.CrossEntropyLoss()
        probe_out_dim = 3
        metric_name = "Balanced_Accuracy"
        task_weight = 0

    elif cfg.modality_y == 'cmr':
        encoder_y = CMREncoder(embedding_dim=cfg.model.embedding_dim)
        collate_fn = None
        eval_collate_fn = None
        
        dataset_class = ECGCMRDataset
        eval_dataset_class = ECGCMRDataset
        task_cls = torch.nn.MSELoss()
        probe_out_dim = 1
        metric_name = "MSE"
        task_weight = 0

    elif cfg.modality_y == 'cxr':
        # CXRs are always precomputed RAD-DINO CLS features: only the projection trains.
        encoder_y = CXREncoder(embedding_dim=cfg.model.embedding_dim)
        cxr_kwargs = dict(
            data_dir=cfg.modality.data_dir,
            max_time_diff_hours=cfg.modality.max_time_diff_hours,
        )
        dataset_class = partial(
            ECGCXRCLIPDataset,
            embeddings_dir=cfg.modality.embeddings_dir,
            **cxr_kwargs,
        )
        eval_dataset_class = partial(ECGCXRLabelsDataset, **cxr_kwargs)
        collate_fn = None
        eval_collate_fn = None
        task_cls = None  # masked multi-label BCE, see compute_task_loss
        probe_out_dim = len(CXR_PROBE_LABELS)
        metric_name = "ROC-AUC"
        task_weight = 0

    else:
        raise ValueError(f"Unsupported modality_y: {cfg.modality_y}")


    if cfg.model.freeze_y_encoder:
         encoder_y.freeze_encoder()

    model = CLIPModel(ecg_encoder=encoder_ecg,pairing_modality_encoder=encoder_y, embedding_dim=cfg.model.embedding_dim, probe_out_dim=probe_out_dim).to(device)
    log_trainable_parameters(model, cfg.modality_y)
    clip_criterion = CLIPLoss(temperature=cfg.model.temperature).to(device)

    wandb.define_metric("global_step")
    wandb.define_metric("Train/batch_loss", step_metric="global_step")
    wandb.define_metric("Train/batch_clip_loss", step_metric="global_step")
    wandb.define_metric("Train/batch_task_loss", step_metric="global_step")
    wandb.define_metric("Train/lr_clip", step_metric="global_step")

    wandb.define_metric("probe_step")
    wandb.define_metric("Online Eval/Train_loss", step_metric="probe_step")
    wandb.define_metric("Online Eval/Valid_loss", step_metric="probe_step")
    wandb.define_metric(f"Online Eval/Valid_{metric_name}", step_metric="probe_step")
    wandb.define_metric(f"Online Eval/Valid_{metric_name}/*", step_metric="probe_step")
    wandb.define_metric("Online Eval/lr_probe", step_metric="probe_step")

    wandb.define_metric("epoch")
    wandb.define_metric("Train/epoch_loss", step_metric="epoch")
    wandb.define_metric("Train/epoch_clip_loss", step_metric="epoch")
    wandb.define_metric("Train/epoch_task_loss", step_metric="epoch")
    wandb.define_metric("Valid/epoch_loss", step_metric="epoch")
    wandb.define_metric("Valid/epoch_clip_loss", step_metric="epoch")
    wandb.define_metric("Valid/epoch_task_loss", step_metric="epoch")
    wandb.define_metric(f"Valid/epoch_{metric_name}", step_metric="epoch")
    wandb.define_metric("Online Eval/Epoch_Valid_loss", step_metric="epoch")
    wandb.define_metric(f"Online Eval/Epoch_Best_{metric_name}", step_metric="epoch")
    wandb.define_metric(f"Online Eval/Epoch_Best_{metric_name}/*", step_metric="epoch")
    wandb.define_metric("lr_clip", step_metric="epoch")

    # Dataset and Dataloader
    train_dataset = dataset_class(setting=TrainSetting.TRAIN, num_samples=cfg.train.num_samples)
    val_dataset = dataset_class(setting=TrainSetting.VALID, num_samples=cfg.train.num_samples)

    eval_train_dataset = eval_dataset_class(setting=TrainSetting.TRAIN, num_samples=cfg.train.num_samples)
    eval_val_dataset = eval_dataset_class(setting=TrainSetting.VALID, num_samples=cfg.train.num_samples)
    
    log_dataset_distributions(eval_train_dataset, eval_val_dataset, cfg.modality_y)
    wandb.log({
        'Data Distribution/Pretrain': len(train_dataset),
        'Data Distribution/Pretrain-Valid': len(val_dataset),
    })
    
    g = torch.Generator()
    g.manual_seed(seed)
    
    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=cfg.train.batch_size, 
        shuffle=True, 
        num_workers=cfg.train.num_workers, 
        collate_fn=collate_fn,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_dataloader = DataLoader(
        val_dataset, 
        batch_size=cfg.train.batch_size, 
        shuffle=False, 
        num_workers=cfg.train.num_workers, 
        collate_fn=collate_fn,
        worker_init_fn=seed_worker,
        generator=g,
    )

    eval_train_dataloader = DataLoader(
        eval_train_dataset, 
        batch_size=cfg.train.batch_size, 
        shuffle=True, 
        num_workers=cfg.train.num_workers, 
        collate_fn=eval_collate_fn,
        worker_init_fn=seed_worker,
        generator=g,
    )
    eval_val_dataloader = DataLoader(
        eval_val_dataset, 
        batch_size=cfg.train.batch_size, 
        shuffle=False, 
        num_workers=cfg.train.num_workers, 
        collate_fn=eval_collate_fn,
        worker_init_fn=seed_worker,
        generator=g,
    )

    # Optimizer and Scheduler for joint CLIP + modality Y task training
    optimizer = optim.AdamW(
        [p for n, p in model.named_parameters() if not n.startswith('ecg_probe.')],
        lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    # linear warmup over the first warmup_ratio of steps, then cosine decay; stepped per batch
    scheduler = warmup_cosine_scheduler(
        optimizer, len(train_dataloader) * cfg.train.epochs, cfg.train.get('warmup_ratio', 0.1)
    )

    best_val_metric = -float('inf')

    clip_weight = cfg.train.get('clip_weight', 1.0)
    task_weight = cfg.train.get('task_weight', 0)
    probe_steps = cfg.train.get('probe_steps')
    probe_lr = cfg.train.get('probe_lr')
    eval_every_n_epochs = cfg.train.get('eval_every_n_epochs') or eval_every_n_epochs_defaults.get(cfg.modality_y, 1)

    scaler = GradScaler()
    global_step = 0

    logger.info(
        f"Starting CLIP + {cfg.modality_y} task training (lr={cfg.train.lr}) "
        f"with online linear probe eval ({probe_steps} steps from scratch, probe_lr={probe_lr}) every {eval_every_n_epochs} epochs"
    )
    for epoch in range(cfg.train.epochs):
        avg_train_loss, avg_train_clip, avg_train_task, global_step = train_clip_epoch(
            model, train_dataloader, optimizer, clip_criterion, task_cls,
            device, cfg, clip_weight, task_weight, epoch, scaler, global_step, scheduler
        )

        current_lr_clip = scheduler.get_last_lr()[0]  # lr at the end of this epoch

        do_eval = (epoch + 1) % eval_every_n_epochs == 0 or (epoch + 1) == cfg.train.epochs
        avg_val_loss = avg_val_clip = avg_val_task = val_y_metric = None
        epoch_best_probe_metric = probe_val_loss = epoch_best_probe_state = None
        if do_eval:
            avg_val_loss, avg_val_clip, avg_val_task, val_y_metric = validate_clip_epoch(
                model, val_dataloader, clip_criterion, task_cls,
                device, cfg, clip_weight, task_weight, epoch
            )

            epoch_best_probe_metric, probe_val_loss, epoch_best_probe_state = run_online_probe_eval(
                model,
                eval_train_dataloader,
                eval_val_dataloader,
                task_cls,
                device,
                cfg,
                epoch,
                probe_steps,
                probe_lr,
                metric_name,
            )

        if epoch_best_probe_state is not None:
            # the probe fitted at this eval (standardization folded in, applies to raw ECG features)
            model.ecg_probe.load_state_dict({k: v.to(device) for k, v in epoch_best_probe_state.items()})

        def training_state(val_metric):
            return {
                'epoch': epoch,
                'global_step': global_step,
                'model_state_dict': model.state_dict(),
                'ecg_encoder_state_dict': model.ecg_encoder.state_dict(),
                'modality_y_encoder_state_dict': model.pairing_modality_encoder.state_dict(),
                'ecg_probe_state_dict': model.ecg_probe.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'metric_name': metric_name,
                # online linear probe metric of this epoch (None if not evaluated); MSE stored as MSE
                'val_metric': None if val_metric is None else (-val_metric if metric_name == "MSE" else val_metric),
                'best_val_metric': (None if best_val_metric == -float('inf')
                                    else -best_val_metric if metric_name == "MSE" else best_val_metric),
                'val_loss': None if avg_val_loss is None else float(avg_val_loss),
                'val_clip_loss': None if avg_val_clip is None else float(avg_val_clip),
                'val_task_loss': None if avg_val_task is None else float(avg_val_task),
            }

        if epoch_best_probe_metric is not None and epoch_best_probe_metric > best_val_metric:
            best_val_metric = float(epoch_best_probe_metric)
            logged_best = -best_val_metric if metric_name == "MSE" else best_val_metric
            suffix = f"_ep{epoch:03d}_{metric_name.lower()}{logged_best:.4f}"
            paths = save_checkpoints(output_dir, "best", suffix, model, cfg.modality_y,
                                     training_state(epoch_best_probe_metric))
            logger.info(
                f"Epoch {epoch} | Saved best model & encoders by online lin probe ({metric_name}: {logged_best:.4f}) "
                f"-> {', '.join(paths)}"
            )

        # last model: overwritten every epoch
        save_checkpoints(output_dir, "last", "", model, cfg.modality_y, training_state(epoch_best_probe_metric))

        log_dict = {
            "epoch": epoch,
            "Train/epoch_loss": avg_train_loss,
            "Train/epoch_clip_loss": avg_train_clip,
            "Train/epoch_task_loss": avg_train_task,
            "lr_clip": current_lr_clip,
        }
        if do_eval:
            log_dict.update({
                "Valid/epoch_loss": avg_val_loss,
                "Valid/epoch_clip_loss": avg_val_clip,
                "Valid/epoch_task_loss": avg_val_task,
            })
        if val_y_metric is not None:
            log_dict[f"Valid/epoch_{metric_name}"] = -val_y_metric if metric_name == "MSE" else val_y_metric
        if probe_val_loss is not None:
            log_dict["Online Eval/Epoch_Valid_loss"] = probe_val_loss
        if epoch_best_probe_metric is not None:
            log_dict[f"Online Eval/Epoch_Best_{metric_name}"] = (
                -epoch_best_probe_metric if metric_name == "MSE" else epoch_best_probe_metric
            )
        wandb.log(log_dict)

    wandb.finish()

if __name__ == "__main__":
    train()
