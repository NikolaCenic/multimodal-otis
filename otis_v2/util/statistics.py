# Copyright (c) Oezguen Turgut.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
import torch


def norm(data:torch.Tensor, attn_mask:torch.Tensor=None) -> torch.Tensor:
    """
    Zero-normalise data to have mean=0 and standard_deviation=1

    Parameters
    ----------
    data, attn_mask: (B, C, H, W)
    """
    if attn_mask is None:
        mean = torch.mean(data, dim=-1, keepdim=True)
        var = torch.var(data, dim=-1, keepdim=True)
        
        return (data - mean) / (var + 1e-9)**0.5
    else:
        mean = torch.sum(data, dim=-1, keepdim=True) / (torch.sum(attn_mask, dim=-1, keepdim=True) + 1e-9)

        # aux_mask matrix is introduced to make sure that the data (zero) padding is not effected by the norm operations
        # i.e. zero entries remain untouched after the norm operations 
        aux_mask = ((1 - attn_mask) * mean)
        var = torch.sum((data - mean + aux_mask)**2, dim=-1, keepdim=True) / (torch.sum(attn_mask, dim=-1, keepdim=True) + 1e-9)
        
        return (data - mean + aux_mask) / (var + 1e-9)**0.5

def ncc(data_0:torch.Tensor, data_1:torch.Tensor, attn_mask:torch.Tensor=None, keep_batch:bool=False) -> torch.Tensor:
    """
    Zero-normalised cross-correlation coefficient between two data sets

    Zero-normalised cross-correlation equals the cosine of the angle between the unit vectors F and T, 
    being thus 1 if and only if F equals T multiplied by a positive scalar. 

    Parameters
    ----------
    data_0, data_1, attn_mask : (B, C, H, W)
    """
    nb_of_signals = 1
    if attn_mask is None:
        for dim in range(data_0.dim() - 1): # all but the last dimension (which is the actual signal)
            # (B)
            nb_of_signals = nb_of_signals * data_0.shape[dim]

        # (B, C, H)
        cross_corrs = torch.sum(norm(data=data_0) * norm(data=data_1), dim=-1) / (data_0.shape[-1] + 1e-9)
    else:
        for dim in range(data_0.dim() - 2):
            # (B)
            nb_of_signals = nb_of_signals * data_0.shape[dim]

        # check whether a channel is padding (only zero elements) or signal (at least one non-zero element)
        # (B, C)
        nb_of_channels = torch.max(attn_mask, dim=-1)[0].sum(-1)
        nb_of_signals = nb_of_signals * nb_of_channels
        # (B, C, H)
        nb_of_signals = nb_of_signals.unsqueeze(-1)

        # (B, C, H)
        cross_corrs = torch.sum(norm(data=data_0, attn_mask=attn_mask) * norm(data=data_1, attn_mask=attn_mask), dim=-1) / (torch.sum(attn_mask, dim=-1) + 1e-9)

    if keep_batch == True:
        # compute ncc of each sample
        nb_of_signals = nb_of_signals / cross_corrs.shape[0]
        # (B, C, H)
        ncc = cross_corrs / nb_of_signals
        # (B)
        ncc = ncc.flatten(1).sum(-1)
    else:
        # compute ncc of the entire batch
        ncc = (cross_corrs / nb_of_signals).sum()

    return ncc

def masked_mean(tensor, attn_mask=None, dim=None, keep_dim=False):
    """
        Determine the mean while considering the attention mask

        tensor: (B, N, D)
        attn_mask: (B, N)
    """
    if attn_mask is None:
        if dim is None:
            return torch.mean(tensor)
        else:
            return torch.mean(tensor, dim=dim, keepdim=keep_dim)
    else:
        tensor_masked = tensor * attn_mask.unsqueeze(-1)
        if dim is None:
            return torch.sum(tensor_masked) / (torch.sum(attn_mask.unsqueeze(-1).repeat(1, 1, tensor.shape[-1])) + 1e-9)
        else:
            numerator = torch.sum(tensor_masked, dim=dim, keepdim=keep_dim)
            denominator = torch.sum(attn_mask.unsqueeze(-1).repeat(1, 1, tensor.shape[-1]), dim=dim, keepdim=keep_dim) + 1e-9
            return numerator / denominator

def koleo_loss(tokens: torch.Tensor, group_size: int = None, eps: float = 1e-8) -> torch.Tensor:
    """
    KoLeo regulariser (Kozachenko-Leonenko estimator).
    Encourages a uniform spread of tokens in the embedding space by maximising
    the average log-distance to each token's nearest neighbour.

    Returns 0 when fewer than 2 tokens are provided.

    Reference: Sablayrolles et al., "Spreading vectors for similarity search", ICLR 2019
               (used in DINOv2 / DINOv3 for [CLS] / patch token regularisation)

    Parameters
    ----------
    tokens : (K, D) — token embeddings
    group_size : int, optional
        If set, split the batch into non-overlapping groups of this many tokens
        and compute KoLeo per group, then average. Matches DINOv3's
        "distributed implementation of Koleo ... applied in small batches of 16
        samples" (DINOv3 §3.2). The tail (K % group_size) is dropped.

    Returns
    -------
    scalar loss (lower = more uniform)
    """
    if tokens.shape[0] < 2:
        return torch.tensor(0.0, device=tokens.device)

    # compute in float32 — latent comes from autocast (float16) and the
    # pairwise-distance formula (2 - 2*dot) suffers from catastrophic
    # cancellation in half precision when tokens are similar
    tokens = tokens.float()
    tokens = torch.nn.functional.normalize(tokens, dim=-1)

    if group_size is not None and tokens.shape[0] >= 2 * group_size:
        # drop tail so every group has exactly group_size tokens
        n_groups = tokens.shape[0] // group_size
        tokens = tokens[: n_groups * group_size].reshape(n_groups, group_size, -1)
        # pairwise distances per group  (G, g, g)
        dots = torch.bmm(tokens, tokens.transpose(1, 2))
        dists = torch.sqrt((2.0 - 2.0 * dots).clamp(min=1e-8))
        inf_diag = torch.diag(torch.full((group_size,), float('inf'), device=tokens.device))
        dists = dists + inf_diag.unsqueeze(0)
        min_dists, _ = dists.min(dim=-1)
        return -torch.log(min_dists + eps).mean()

    # pairwise distances  (K, K)
    dots = torch.mm(tokens, tokens.T)
    dists = torch.sqrt((2.0 - 2.0 * dots).clamp(min=1e-8))
    # mask out self-distances without inplace op (fill_diagonal_ breaks autograd)
    inf_diag = torch.diag(torch.full((tokens.shape[0],), float('inf'), device=tokens.device))
    dists = dists + inf_diag
    # nearest-neighbour distance for each token
    min_dists, _ = dists.min(dim=-1)
    # KoLeo loss = negative mean log nearest-neighbour distance
    return -torch.log(min_dists + eps).mean()


def rankme(z: torch.Tensor, eps: float = 1e-7,
           valid_mask: torch.Tensor = None) -> torch.Tensor:
    """
    RankMe — effective-rank diagnostic of self-supervised representations.

    Computes the exponentiated Shannon entropy of the singular-value spectrum:
        RankMe(Z) = exp(-Σ_i p_i log p_i),    p_i = σ_i(Z) / ‖σ(Z)‖_1 + ε
    Bounded in [1, min(n, d)]. Higher = more directions used = less collapsed.

    Reference: Garrido, Balestriero, Najman, LeCun.
        "RankMe: Assessing the Downstream Performance of Pretrained
         Self-Supervised Representations by Their Rank", ICML 2023.

    Parameters
    ----------
    z : (..., D) tensor of token embeddings (raw, un-normalised).
        Higher-rank inputs are flattened to (N, D); D is the last dim.
    valid_mask : optional tensor broadcastable to ``z.shape[:-1]``, in {0, 1}.
        When provided, rows where the mask is 0 are dropped from ``z``
        before the rank computation — used to exclude padded variate
        slots that would otherwise collapse onto a single direction and
        depress the rank.
    eps : numerical stabiliser inside the log/division.

    Returns
    -------
    scalar tensor on z.device.
    """
    if z.dim() > 2:
        z = z.reshape(-1, z.shape[-1])
    if valid_mask is not None:
        z = z[valid_mask.reshape(-1).bool()]
        if z.shape[0] < 2:
            return torch.zeros((), device=z.device, dtype=torch.float32)
    # eigvalsh of the smaller-side Gram matrix avoids a full SVD; cuSOLVER prefers
    # fp32 to bf16/fp16, so we cast. Wrapped in no_grad: this is a diagnostic and
    # backward through eigvalsh is unstable near degenerate spectra.
    with torch.no_grad():
        z = z.float()
        n, d = z.shape
        if n >= d:
            gram = z.T @ z                                # (d, d)
        else:
            gram = z @ z.T                                # (n, n)
        evals = torch.linalg.eigvalsh(gram).clamp(min=0)
        singular = evals.sqrt()
        p = singular / (singular.sum() + eps)
        entropy = -(p * (p + eps).log()).sum()
        return entropy.exp()


def masked_var(tensor, attn_mask=None, dim=None, keep_dim=False):
    """
        Determine the variance while considering the attention mask

        tensor: (B, N, D)
        attn_mask: (B, N)
    """
    if attn_mask is None:
        if dim is None:
            return torch.var(tensor)
        else:
            return torch.var(tensor, dim=dim, keepdim=keep_dim)
    else:
        tensor_masked = tensor * attn_mask.unsqueeze(-1)
        deviations = tensor_masked - masked_mean(tensor, attn_mask, dim=dim, keep_dim=True)
        deviations = deviations * attn_mask.unsqueeze(-1)
        squared_deviations = (deviations ** 2) * attn_mask.unsqueeze(-1)
        if dim is None:
            return torch.sum(squared_deviations) / (torch.sum(attn_mask.unsqueeze(-1).repeat(1, 1, tensor.shape[-1])) - 1 + 1e-9)
        else:
            return torch.sum(squared_deviations, dim=dim, keepdim=keep_dim) / (torch.sum(attn_mask.unsqueeze(-1).repeat(1, 1, tensor.shape[-1]), dim=dim, keepdim=keep_dim) - 1 + 1e-9)