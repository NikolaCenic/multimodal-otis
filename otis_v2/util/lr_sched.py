# Copyright (c) Oezguen Turgut.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# MAE:  https://github.com/facebookresearch/mae
# --------------------------------------------------------

import math

def adjust_learning_rate(optimizer, epoch, args, warmup_fraction=0.1):
    """Decay the learning rate with half-cycle cosine after warmup.

    Supports per-group ``base_lr`` for hybrid optimizers (e.g. MUON + AdamW).
    """
    if args.min_lr == args.blr:
        return args.min_lr
    warmup_epochs = int(args.epochs * warmup_fraction)
    if epoch < warmup_epochs:
        multiplier = epoch / warmup_epochs
    else:
        multiplier = (args.min_lr / args.lr) + (1.0 - args.min_lr / args.lr) * 0.5 * \
            (1. + math.cos(math.pi * (epoch - warmup_epochs) / (args.epochs - warmup_epochs)))
    for param_group in optimizer.param_groups:
        base = param_group.get("base_lr", args.lr)
        scale = param_group.get("lr_scale", 1.0)
        param_group["lr"] = base * multiplier * scale
    return args.lr * multiplier

def adjust_learning_rate_wsd(optimizer, epoch, args, warmup_fraction=0.1, decay_fraction=0.1):
    """
    Warmup-Stable-Decay (WSD) learning rate schedule with optional re-warmup
    for the annealing phase.

    - Warmup: linearly increase the learning rate from 0 to the peak learning rate over the warmup epochs.
    - Stable: keep the learning rate constant at the peak learning rate for the epochs between warmup and decay.
    - Decay (annealing): if annealing_rewarmup_epochs > 0, a brief re-warmup ramps from min_lr to peak LR
      before cosine decay continues; otherwise cosine annealing from peak LR to min LR.

    Supports per-group ``base_lr`` for hybrid optimizers (e.g. MUON + AdamW).
    When ``base_lr`` is present in a param group, the schedule is computed
    relative to that value instead of ``args.lr``.

    Args:
        warmup_fraction: Fraction of total epochs to use for the warmup phase (default: 0.1).
        decay_fraction: Fraction of total epochs to use for the decay phase (default: 0.1).
                        For example, with 100 total epochs and decay_fraction=0.1, the last 10 epochs will be decay.
    """
    if args.min_lr == args.blr:
        return args.min_lr

    # Calculate the epoch when decay phase starts
    warmup_epochs = int(args.epochs * warmup_fraction)
    decay_epochs = int(args.epochs * decay_fraction)
    decay_start_epoch = args.epochs - decay_epochs

    rewarmup_epochs = getattr(args, 'annealing_rewarmup_epochs', 0)

    # Compute schedule multiplier: 0 at start of warmup, 1 at peak, decays during decay phase
    min_lr_ratio = args.min_lr / args.lr if args.lr > 0 else 0

    if epoch < warmup_epochs:
        # Warmup phase: linear ramp from 0 to 1
        multiplier = epoch / warmup_epochs
    elif epoch < decay_start_epoch:
        # Stable phase: constant at peak
        multiplier = 1.0
    elif rewarmup_epochs > 0 and epoch < decay_start_epoch + rewarmup_epochs:
        # Re-warmup at the start of annealing: ramp from min_lr_ratio to 1
        rewarmup_progress = (epoch - decay_start_epoch) / rewarmup_epochs
        multiplier = min_lr_ratio + (1.0 - min_lr_ratio) * rewarmup_progress
    else:
        # Decay phase: cosine annealing from 1 to min_lr_ratio
        effective_decay_start = decay_start_epoch + rewarmup_epochs
        effective_decay_epochs = max(decay_epochs - rewarmup_epochs, 1)
        progress = (epoch - effective_decay_start) / effective_decay_epochs
        multiplier = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1. + math.cos(math.pi * progress))

    for param_group in optimizer.param_groups:
        base = param_group.get("base_lr", args.lr)
        scale = param_group.get("lr_scale", 1.0)
        param_group["lr"] = base * multiplier * scale

    # Return the default (AdamW) lr for logging
    return args.lr * multiplier