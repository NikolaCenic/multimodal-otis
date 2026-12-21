import math
import torch.optim as optim


def warmup_cosine_scheduler(optimizer, total_steps, warmup_ratio=0.1):
    """Linear warmup over the first `warmup_ratio` of `total_steps`, then cosine decay to 0.

    Step it once per optimizer step (not per epoch).
    """
    warmup_steps = int(total_steps * warmup_ratio)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
