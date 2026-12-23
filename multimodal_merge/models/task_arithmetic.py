from multimodal_merge.models.weight_merging_base import StaticMergeModel, load_for_merging, mergeable_parameters


def task_arithmetic(base, encoders, scale):
    """W = W_base + scale * sum_i (W_i - W_base) (Ilharco et al., 2023). scale = 1/N is the plain average."""
    return {k: p + scale * sum(e[k] - p for e in encoders) for k, p in base.items()}


class TaskArithmeticModel(StaticMergeModel):
    """W = W_base + scale * sum_i (W_i - W_base).

    Args (others as in MultiOTiSBase):
        scale: one factor for all encoders, to be tuned on val. 1/N is the plain average.
        base_path: checkpoint the encoders were fine-tuned from. None -> the OTiS pretrained weights.
    """

    def __init__(self, modality_paths, otis_size='base', num_tasks=1, freeze_encoders=True,
                 hidden_dim=None, dropout=0.0, scale=0.4, base_path=None):
        super().__init__(modality_paths, otis_size, num_tasks, freeze_encoders, hidden_dim, dropout)
        base, encoders = load_for_merging(modality_paths, otis_size, base_path)
        self._set_merged(base, task_arithmetic(mergeable_parameters(base),
                                               [mergeable_parameters(e) for e in encoders.values()], scale))
