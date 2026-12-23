"""Klinikum ECGs with LVEF classes (3 exclusive classes), from /opt/data/echo-ecg/klinikum/ecg-echo/lvef_classification.

The splits agree with the ECG-echo CLIP splits: train patients are in pretrain, val in val and test in test.
"""
import os

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from multimodal_clip.datasets.utils import TrainSetting, klinikum_to_500hz, load_ecg
from multimodal_merge.datasets.ecg_tasks import ECG_LENGTH, preprocess_ecg

LVEF_DIR = '/opt/data/echo-ecg/klinikum/ecg-echo/lvef_classification'
LVEF_CLASSES = ['lvef_le_40', 'lvef_41_49', 'lvef_ge_50']  # lvef_class 0, 1, 2


class ECGLVEFDataset(Dataset):
    """Returns (ecg (12, 5000), one-hot label (3,)), so it can be used like ECGTasksDataset with one task per class.

    Args:
        setting: TrainSetting (or 'train' / 'val' / 'test').
        balanced_train: use train_balanced.csv, a subset of train.csv with equally many ECGs per class.
        resample: bring the 1000 Hz ECGs to 500 Hz. False cuts them to their first 5 s, played at half speed,
            as in the ECG-echo CLIP training before it resampled too; for encoders from then.
        preprocess, num_samples: as in ECGTasksDataset.
    """

    def __init__(self, setting, data_dir=LVEF_DIR, preprocess=True, num_samples=None, balanced_train=False,
                 resample=True):
        self.setting = TrainSetting(setting)
        self.tasks = list(LVEF_CLASSES)
        self.preprocess = preprocess
        self.resample = resample
        balanced = balanced_train and self.setting == TrainSetting.TRAIN
        self.source = os.path.join(data_dir, f'{self.setting.value}{"_balanced" if balanced else ""}.csv')
        df = pd.read_csv(self.source)
        if num_samples is not None and 0 < num_samples < len(df):
            df = df.sample(num_samples, random_state=0).sort_index()
        self.labels = F.one_hot(torch.tensor(df['lvef_class'].astype(int).tolist()), len(LVEF_CLASSES)).float()
        self.paths = df['ecg_filename'].tolist()
        # One ECG per patient, so no patient id is needed to group them
        self.info = pd.DataFrame({'ecg_study_id': [os.path.splitext(os.path.basename(p))[0] for p in self.paths],
                                  'lvef_raw': df['lvef_raw'].tolist()})

    def task_counts(self):
        """One row per class, with the columns of ECGTasksDataset.task_counts."""
        pos = self.labels.sum(0).int()
        return pd.DataFrame({'task': self.tasks, 'positive': pos.tolist(), 'negative': (len(self) - pos).tolist(),
                             'unknown': 0, 'positive_percent': (100 * pos / len(self)).tolist()})

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        ecg = load_ecg(self.paths[idx])
        if self.resample:
            ecg = klinikum_to_500hz(ecg)
        if self.preprocess:
            return preprocess_ecg(ecg), self.labels[idx]
        ecg = torch.nan_to_num(ecg[:, :ECG_LENGTH].float())
        return F.pad(ecg, (0, ECG_LENGTH - ecg.shape[1])), self.labels[idx]
