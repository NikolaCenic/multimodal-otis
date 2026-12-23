"""Train a merge model with frozen OTiS encoders on MIMIC disease labels or Klinikum LVEF classes.

Configured by configs/config.yaml; dataset=mimic (default) or dataset=lvef.

Run from the repo root:
    python -m multimodal_merge.train merge=feature_concat 'modality_paths={cxr: /a.pth, echo: /b.pth}'
"""
import logging
import os
import random
import secrets
import string
import sys
from datetime import datetime

import hydra
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import wandb
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, BASE_DIR)

from multimodal_clip.lr_schedule import warmup_cosine_scheduler  # noqa: E402
from multimodal_merge.datasets import (  # noqa: E402
    LVEF_CLASSES, ECGLVEFDataset, ECGTasksDataset, EncoderECGDataset, resolve_ecg_sources, resolve_tasks)
from multimodal_merge.models import MERGE_MODELS  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------- setup

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_multiclass(cfg):
    """LVEF classes exclude each other (softmax); the MIMIC tasks are independent (one sigmoid each)."""
    if cfg.dataset_name not in ('mimic', 'lvef'):
        raise ValueError(f"dataset_name must be 'mimic' or 'lvef', got {cfg.dataset_name!r}")
    return cfg.dataset_name == 'lvef'


def build_datasets(cfg, tasks):
    splits = ['train', 'val'] + (['test'] if cfg.eval_test else [])
    if is_multiclass(cfg):
        return {
            split: ECGLVEFDataset(
                split, data_dir=cfg.data.data_dir, preprocess=cfg.data.preprocess,
                num_samples=cfg.data.num_samples_train if split == 'train' else cfg.data.num_samples_eval,
                balanced_train=cfg.data.balanced_train, resample=cfg.data.resample,
            ) for split in splits
        }
    return {
        split: ECGTasksDataset(
            split, tasks, data_dir=cfg.data.data_dir, preprocess=cfg.data.preprocess,
            num_samples=cfg.data.num_samples_train if split == 'train' else cfg.data.num_samples_eval,
            max_hours_since_arrival=cfg.data.max_hours_since_arrival,
            first_ecg_per_stay=cfg.data.first_ecg_per_stay_train if split == 'train' else cfg.data.first_ecg_per_stay_eval,
            mask_unknown_hf_type=cfg.data.mask_unknown_hf_type,
        ) for split in splits
    }


def build_loaders(datasets, cfg):
    return {split: DataLoader(dataset, batch_size=cfg.train.batch_size, shuffle=split == 'train',
                              num_workers=cfg.data.num_workers, pin_memory=torch.cuda.is_available())
            for split, dataset in datasets.items()}


def build_gram_loaders(cfg, gram_ecgs, gram_num_samples):
    """{encoder name: loader of unlabelled ECGs} for RegMean."""
    loaders = {}
    for m, source in resolve_ecg_sources(gram_ecgs, list(cfg.modality_paths)).items():
        dataset = EncoderECGDataset(source, gram_num_samples, preprocess=cfg.data.preprocess)
        logger.info(f'RegMean: {len(dataset):,} ECGs from {source} for encoder {m}')
        loaders[m] = DataLoader(dataset, batch_size=cfg.train.batch_size, num_workers=cfg.data.num_workers)
    return loaders


def build_model(cfg, num_tasks):
    kwargs = OmegaConf.to_container(cfg.merge, resolve=True)
    name = kwargs.pop('name')
    if cfg.model.classifier not in ('linear', 'mlp'):
        raise ValueError(f"model.classifier must be 'linear' or 'mlp', got {cfg.model.classifier!r}")
    hidden_dims = list(cfg.model.hidden_dims) if cfg.model.classifier == 'mlp' else None
    if name == 'regmean':
        kwargs['ecg_batches'] = build_gram_loaders(cfg, kwargs.pop('gram_ecgs'), kwargs.pop('gram_num_samples'))
    model = MERGE_MODELS[name](
        OmegaConf.to_container(cfg.modality_paths, resolve=True), otis_size=cfg.model.otis_size,
        num_tasks=num_tasks, freeze_encoders=True, hidden_dim=hidden_dims, dropout=cfg.model.dropout, **kwargs)
    settings = {m: enc.backbone.otis_config for m, enc in getattr(model, 'encoders', {}).items()}
    if any(s != next(iter(settings.values())) for s in settings.values()):
        logger.warning(f'The encoders use different pooling / attention sink settings: {settings}')
    return model


def build_optimizer(model, cfg):
    """AdamW; the weight_merge lambdas get their own lr and no weight decay (it would pull towards the base)."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [{'params': [p for n, p in named if n != 'lambdas'], 'lr': cfg.train.lr}]
    lambdas = [p for n, p in named if n == 'lambdas']
    if lambdas:
        groups.append({'params': lambdas, 'lr': cfg.train.lambda_lr, 'weight_decay': 0.0})
    return torch.optim.AdamW(groups, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)


def autocast(cfg, device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.train.amp and device.type == 'cuda')


# ---------------------------------------------------------------- loss and metrics

def masked_bce(logits, labels, pos_weight=None):
    """BCE averaged over the known labels of each task, then over tasks. NaN labels are ignored."""
    known = ~torch.isnan(labels)
    loss = F.binary_cross_entropy_with_logits(logits.float(), torch.nan_to_num(labels), pos_weight=pos_weight,
                                              reduction='none')
    n = known.sum(0)
    per_task = (loss * known).sum(0) / n.clamp(min=1)
    return per_task[n > 0].mean() if (n > 0).any() else (logits * 0).sum()


def compute_loss(logits, labels, weight, multiclass):
    """Cross-entropy for one-hot labels of exclusive classes (weight: per class), else masked_bce."""
    if multiclass:
        return F.cross_entropy(logits.float(), labels.argmax(1), weight=weight)
    return masked_bce(logits, labels, weight)


def compute_metrics(probs, labels, tasks, multiclass=False):
    """Per-task ROC-AUC, AUPRC and prevalence (the AUPRC of a random model), and macro means.

    Tasks with only one class are NaN and left out of the macro means.
    multiclass: the tasks are exclusive classes, so ROC-AUC and AUPRC are one-vs-rest. Adds recall and F1 of the
    predicted (most probable) class; the macro recall is the balanced accuracy.
    """
    rows = []
    for i, task in enumerate(tasks):
        known = ~np.isnan(labels[:, i])
        y, p = labels[known, i], probs[known, i]
        both = 0 < y.sum() < len(y)
        rows.append({'task': task, 'n': int(known.sum()), 'positives': int(y.sum()),
                     'prevalence': float(y.mean()) if len(y) else np.nan,
                     'ROC-AUC': roc_auc_score(y, p) if both else np.nan,
                     'AUPRC': average_precision_score(y, p) if both else np.nan})
    per_task = pd.DataFrame(rows)
    metrics = ['ROC-AUC', 'AUPRC']
    if multiclass:
        y, pred, classes = labels.argmax(1), probs.argmax(1), range(len(tasks))
        per_task['recall'] = recall_score(y, pred, labels=classes, average=None, zero_division=0)
        per_task['F1'] = f1_score(y, pred, labels=classes, average=None, zero_division=0)
        metrics += ['recall', 'F1']
    return per_task, {m: float(per_task[m].mean()) for m in metrics}


# ---------------------------------------------------------------- training

def train_epoch(model, loader, optimizer, scheduler, pos_weight, cfg, device, epoch):
    model.train()
    total, n = 0.0, 0
    for step, (ecg, labels) in enumerate(tqdm(loader, desc=f'Train epoch {epoch}', leave=False)):
        ecg, labels = ecg.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with autocast(cfg, device):
            logits = model(ecg)
        loss = compute_loss(logits, labels, pos_weight, is_multiclass(cfg))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.train.grad_clip)
        optimizer.step()
        lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        total, n = total + loss.item() * len(labels), n + len(labels)
        if step % 20 == 0:
            wandb.log({'global_step': epoch * len(loader) + step, 'Train/batch_loss': loss.item(), 'Train/lr': lr})
    return total / n


@torch.no_grad()
def evaluate(model, loader, tasks, cfg, device, desc):
    """Returns (loss, per-task metrics, macro metrics, probabilities (n, num_tasks) in dataset order)."""
    model.eval()
    logits, labels = [], []
    for ecg, y in tqdm(loader, desc=desc, leave=False):
        with autocast(cfg, device):
            logits.append(model(ecg.to(device, non_blocking=True)).float().cpu())
        labels.append(y)
    logits, labels = torch.cat(logits), torch.cat(labels)
    multiclass = is_multiclass(cfg)
    probs = (logits.softmax(1) if multiclass else logits.sigmoid()).numpy()
    loss = compute_loss(logits, labels, None, multiclass).item()
    return loss, *compute_metrics(probs, labels.numpy(), tasks, multiclass), probs


def metric_logs(prefix, loss, per_task, macro):
    logs = {f'{prefix}/loss': loss, **{f'{prefix}/macro_{m}': v for m, v in macro.items()}}
    for row in per_task.to_dict('records'):
        logs.update({f'{prefix}/{m}/{row["task"]}': row[m] for m in macro})
    return logs


# ---------------------------------------------------------------- wandb

def log_task_distributions(datasets):
    """Prevalence and number of positives per task and split, plus a table with all counts."""
    import plotly.graph_objects as go

    counts = {split: d.task_counts() for split, d in datasets.items()}
    colors = {'train': 'steelblue', 'val': 'coral', 'test': 'seagreen'}
    logs = {}
    for column, title in (('positive_percent', 'Positive ECGs per task (% of known labels)'),
                          ('positive', 'Number of positive ECGs per task')):
        fmt = '.1f' if column == 'positive_percent' else ',d'
        fig = go.Figure([go.Bar(name=f'{s} (n={len(datasets[s]):,})', x=c['task'], y=c[column],
                                marker_color=colors[s], text=[format(v, fmt) for v in c[column]])
                         for s, c in counts.items()])
        fig.update_layout(title=title, barmode='group', xaxis_tickangle=-35, height=550)
        logs[f'Data/{column}'] = fig
    table = pd.concat([c.assign(split=s, ecgs=len(datasets[s])) for s, c in counts.items()])
    logs['Data/task_counts'] = wandb.Table(dataframe=table[['split', 'task', 'ecgs', 'positive', 'negative', 'unknown',
                                                            'positive_percent']].reset_index(drop=True))
    for s, d in datasets.items():
        logs[f'Data/{s}_ecgs'] = len(d)
        logs.update({f'Data/{s}_{name}': d.info[column].nunique()
                     for name, column in (('stays', 'hadm_id'), ('patients', 'subject_id')) if column in d.info})
        logger.info(f'{s}: {len(d):,} ECGs\n{counts[s].round(1).to_string(index=False)}')
    wandb.log(logs)


def define_wandb_metrics():
    wandb.define_metric('epoch')
    wandb.define_metric('global_step')
    for m in ('batch_loss', 'lr'):
        wandb.define_metric(f'Train/{m}', step_metric='global_step')
    for m in ('Train/epoch_loss', 'Valid/*', 'Lambdas/*'):
        wandb.define_metric(m, step_metric='epoch')


# ---------------------------------------------------------------- main

def fit(model, loaders, datasets, tasks, cfg, device, output_dir):
    """Train, keep the weights with the best val macro ROC-AUC (also saved to best.pth) and load them at the end."""
    pos_weight = None
    if cfg.train.pos_weight == 'balanced':
        c = datasets['train'].task_counts()
        positive = c['positive'].clip(lower=1)
        weight = len(datasets['train']) / (len(tasks) * positive) if is_multiclass(cfg) else c['negative'] / positive
        pos_weight = torch.tensor(weight.to_numpy(), dtype=torch.float32, device=device)
    elif cfg.train.pos_weight != 'none':
        raise ValueError(f"train.pos_weight must be 'none' or 'balanced', got {cfg.train.pos_weight!r}")

    optimizer = build_optimizer(model, cfg)
    scheduler = warmup_cosine_scheduler(optimizer, len(loaders['train']) * cfg.train.epochs, cfg.train.warmup_ratio)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    best = {'auc': -float('inf'), 'epoch': None, 'state': None}

    for epoch in range(cfg.train.epochs):
        train_loss = train_epoch(model, loaders['train'], optimizer, scheduler, pos_weight, cfg, device, epoch)
        val_loss, per_task, macro, _ = evaluate(model, loaders['val'], tasks, cfg, device, f'Val epoch {epoch}')
        logs = {'epoch': epoch, 'Train/epoch_loss': train_loss, **metric_logs('Valid', val_loss, per_task, macro)}
        if hasattr(model, 'lambda_dict'):
            logs.update({f'Lambdas/{g}/{m}': v for g, row in model.lambda_dict().items() for m, v in row.items()})
        wandb.log(logs)
        logger.info(f'Epoch {epoch:3d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | '
                    f'val ROC-AUC {macro["ROC-AUC"]:.4f} | val AUPRC {macro["AUPRC"]:.4f}')

        if best['state'] is None or macro['ROC-AUC'] > best['auc']:
            params = dict(model.named_parameters())
            best = {'auc': macro['ROC-AUC'] if not np.isnan(macro['ROC-AUC']) else -float('inf'), 'epoch': epoch,
                    'state': {n: params[n].detach().cpu().clone() for n in trainable}}
            # Only the trained parameters: rebuild with build_model(config) and load with strict=False
            torch.save({'trainable_state_dict': best['state'], 'config': OmegaConf.to_container(cfg, resolve=True),
                        'tasks': tasks, 'epoch': epoch, 'val_metrics': per_task.to_dict('records')},
                       os.path.join(output_dir, 'best.pth'))
        patience = cfg.train.early_stopping_patience
        if patience is not None and epoch - best['epoch'] >= patience:
            logger.info(f'Early stopping: no better val ROC-AUC for {patience} epochs.')
            break

    model.load_state_dict(best['state'], strict=False)
    return best


@hydra.main(version_base=None, config_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs'),
            config_name='config')
def main(cfg: DictConfig):
    run_id = ''.join(secrets.choice(string.ascii_lowercase) for _ in range(6))
    prefix = 'lvef_' if is_multiclass(cfg) else ''
    name = f'{prefix}{cfg.merge.name}_{run_id}_{datetime.now():%d_%m_%Y-%H-%M}'
    set_seed(cfg.train.seed)
    if is_multiclass(cfg):
        tasks = list(LVEF_CLASSES)
    else:
        tasks = resolve_tasks(cfg.tasks if isinstance(cfg.tasks, str) else list(cfg.tasks))
    config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    logger.info(f'Config:\n{OmegaConf.to_yaml(cfg)}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    datasets = build_datasets(cfg, tasks)
    model = build_model(cfg, len(tasks)).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'{cfg.merge.name}: {n_trainable:,} trainable parameters, {len(tasks)} tasks, device {device}')

    output_dir = os.path.join(cfg.output_dir, name)
    os.makedirs(output_dir)
    wandb.init(project='multimodal_merge', name=name,
               config={**config, 'resolved_tasks': tasks, 'trainable_parameters': n_trainable})
    define_wandb_metrics()
    log_task_distributions(datasets)

    loaders = build_loaders(datasets, cfg)
    best = fit(model, loaders, datasets, tasks, cfg, device, output_dir)
    wandb.summary['best_epoch'] = best['epoch']
    wandb.summary['best_val_macro_ROC-AUC'] = best['auc']

    if hasattr(model, 'merged_encoder'):  # usable as a checkpoint in modality_paths
        torch.save(model.merged_encoder().state_dict(), os.path.join(output_dir, 'merged_encoder.pth'))

    for split in ('val', 'test'):
        if split not in loaders:
            continue
        loss, per_task, macro, probs = evaluate(model, loaders[split], tasks, cfg, device, f'Best model {split}')
        per_task.to_csv(os.path.join(output_dir, f'{split}_metrics.csv'), index=False)
        # Kept locally (patient ids), e.g. for patient-level confidence intervals
        pd.concat([datasets[split].info, pd.DataFrame(probs, columns=[f'prob_{t}' for t in tasks]),
                   pd.DataFrame(datasets[split].labels.numpy(), columns=[f'label_{t}' for t in tasks])],
                  axis=1).to_csv(os.path.join(output_dir, f'{split}_predictions.csv'), index=False)
        wandb.summary.update(metric_logs(f'Best/{split}', loss, per_task, macro))
        wandb.log({f'Best/{split}_metrics': wandb.Table(dataframe=per_task)})
        macro_text = ', '.join(f'macro {m} {v:.4f}' for m, v in macro.items())
        logger.info(f'Best model (epoch {best["epoch"]}) on {split}: {macro_text}\n{per_task.round(4).to_string(index=False)}')
    logger.info(f'Saved to {os.path.abspath(output_dir)}')
    wandb.finish()


if __name__ == '__main__':
    main()
