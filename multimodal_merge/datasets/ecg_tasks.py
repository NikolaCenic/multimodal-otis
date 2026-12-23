"""MIMIC ECGs with binary disease labels, from the csvs of /opt/data/mimic/ecg_tasks/prepare_ecg_task_labels.py."""
import os
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from scipy.linalg import solveh_banded
from torch.utils.data import Dataset

from multimodal_clip.datasets.augmentations import ECGNormalisation, baseline_als as baseline_als_sparse
from multimodal_clip.datasets.utils import TrainSetting, load_ecg

ECG_TASKS_DIR = '/opt/data/mimic/ecg_tasks'
ECG_LENGTH = 5000  # 10 s at 500 Hz

CORE_TASKS = [
    'heart_failure', 'systolic_heart_failure', 'cardiomyopathy', 'aortic_valve_disease', 'pulmonary_hypertension',
    'coronary_artery_disease', 'acute_mi', 'atrial_fibrillation', 'pleural_effusion', 'chronic_kidney_disease',
    'hyperkalaemia', 'diabetes',
]
# Not part of 'all': nearly the same label as acute_mi, so MI would count twice in the mean metrics.
EXTRA_TASKS = ['acute_mi_no_type2']


def resolve_tasks(tasks=None):
    """None or 'all' -> CORE_TASKS; else a validated list of task names (a single name is allowed)."""
    if tasks is None or tasks == 'all':
        return list(CORE_TASKS)
    tasks = [tasks] if isinstance(tasks, str) else list(tasks)
    unknown = [t for t in tasks if t not in CORE_TASKS + EXTRA_TASKS]
    if unknown or not tasks or len(set(tasks)) != len(tasks):
        raise ValueError(f'Invalid tasks {tasks} (unknown: {unknown}). Choose unique names from {CORE_TASKS + EXTRA_TASKS}')
    return tasks


@lru_cache(maxsize=4)
def _als_penalty(length, lam):
    """lam * D D^T of the second-difference matrix D, in the upper banded form of solveh_banded."""
    ab = np.zeros((3, length))
    ab[0, 2:] = 1
    ab[1, 1:] = -4
    ab[1, [1, -1]] = -2
    ab[2] = 6
    ab[2, [0, -1]] = 1
    ab[2, [1, -2]] = 5
    return lam * ab


def baseline_als(y, lam=1e7, p=0.3, niter=5):
    """Same as multimodal_clip's baseline_als, but with a banded solver, which is several times faster."""
    if not y.any():  # flat lead
        return np.zeros(len(y))
    penalty = _als_penalty(len(y), lam)
    w = np.ones(len(y))
    for _ in range(niter):
        ab = penalty.copy()
        ab[2] += w
        try:
            z = solveh_banded(ab, w * y, overwrite_ab=True, check_finite=False)
        except np.linalg.LinAlgError:  # numerically singular, e.g. an almost flat lead
            return baseline_als_sparse(y, lam=lam, p=p, niter=niter)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


_normalise = ECGNormalisation(mode='group_wise', groups=[3, 6, 12])


def preprocess_ecg(ecg):
    """(12, L) tensor -> (12, ECG_LENGTH) float tensor.

    The same steps as multimodal_clip's ECGTransforms without augmentation, which the encoders were trained
    with: pad / cut to 10 s, clip to 4 std, remove baseline wander, normalise per lead group.
    """
    ecg = ecg[:, :ECG_LENGTH].float()
    ecg = torch.nn.functional.pad(ecg, (0, ECG_LENGTH - ecg.shape[1]))
    x = np.nan_to_num(ecg.numpy())
    std = x.std()
    x = np.clip(x, -4 * std, 4 * std)
    baseline = np.zeros_like(x)
    for lead in range(len(x)):
        baseline[lead] = baseline_als(x[lead])
    return torch.nan_to_num(torch.from_numpy(_normalise(x - baseline))).float()


class ECGTasksDataset(Dataset):
    """Returns (ecg (12, 5000), labels (num_tasks,)). Labels are 0 / 1, or NaN where unknown (mask in the loss).

    Args:
        setting: TrainSetting (or 'train' / 'val' / 'test').
        tasks: None / 'all' for the 12 core tasks, or a list of task names.
        preprocess: apply preprocess_ecg, which the encoders were trained with. False returns the stored ECG as is.
        num_samples: use a fixed random subset of this many ECGs; None or <= 0 for all.
        max_hours_since_arrival: keep only ECGs recorded within this many hours of arrival. None for all.
        first_ecg_per_stay: keep only the first ECG of each hospital stay.
        mask_unknown_hf_type: set systolic_heart_failure to NaN where heart failure was coded without its type.
    """

    def __init__(self, setting, tasks=None, data_dir=ECG_TASKS_DIR, preprocess=True, num_samples=None,
                 max_hours_since_arrival=None, first_ecg_per_stay=False, mask_unknown_hf_type=True):
        self.setting = TrainSetting(setting)
        self.tasks = resolve_tasks(tasks)
        self.preprocess = preprocess
        self.source = os.path.join(data_dir, f'{self.setting.value}.csv')
        columns = ['subject_id', 'study_id', 'hadm_id', 'ecg_path', 'ecg_time', 'hours_since_arrival', 'hf_type_unknown']
        df = pd.read_csv(self.source, usecols=columns + self.tasks)

        if max_hours_since_arrival is not None:
            df = df[df['hours_since_arrival'] <= max_hours_since_arrival]
        if first_ecg_per_stay:
            df = df.sort_values(['ecg_time', 'study_id']).drop_duplicates('hadm_id').sort_index()
        if num_samples is not None and 0 < num_samples < len(df):
            df = df.sample(num_samples, random_state=0).sort_index()
        if df.empty:
            raise ValueError(f'No ECGs left in {self.source} after filtering.')

        labels = df[self.tasks].astype('float32')
        if mask_unknown_hf_type and 'systolic_heart_failure' in self.tasks:
            labels.loc[df['hf_type_unknown'] == 1, 'systolic_heart_failure'] = np.nan
        self.labels = torch.from_numpy(labels.to_numpy(copy=True))
        self.info = df[['subject_id', 'study_id', 'hadm_id']].reset_index(drop=True)
        self.paths = df['ecg_path'].tolist()

    def task_counts(self):
        """One row per task: positives, negatives, unknown (NaN) and percent positive among the known labels."""
        pos, neg = (self.labels == 1).sum(0), (self.labels == 0).sum(0)
        return pd.DataFrame({'task': self.tasks, 'positive': pos.tolist(), 'negative': neg.tolist(),
                             'unknown': torch.isnan(self.labels).sum(0).tolist(),
                             'positive_percent': (100 * pos / (pos + neg).clamp(min=1)).tolist()})

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        ecg = load_ecg(self.paths[idx])
        ecg = preprocess_ecg(ecg) if self.preprocess else torch.nan_to_num(ecg.float())
        return ecg, self.labels[idx]
