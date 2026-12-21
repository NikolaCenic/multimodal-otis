import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from multimodal_clip.datasets.augmentations import ECGTransforms
from multimodal_clip.datasets.utils import TrainSetting, load_ecg

# Produced by datasets/prepare_ecg_cxr_data.py
ECG_CXR_DATA_DIR = '/opt/data/mimic/ecg-cxr/splits'
# RAD-DINO CLS embeddings of all MIMIC-CXR images, produced by /opt/data/mimic-cxr/extract_cxr_embeddings.py
CXR_EMBEDDINGS_DIR = '/opt/data/mimic-cxr/embeddings/rad-dino'
EMB_FEATURES_FILE = 'features_cls.npy'
EMB_DONE_FILE = 'done.npy'
EMB_INDEX_FILE = 'index.csv'

CHEXPERT_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Enlarged Cardiomediastinum',
    'Fracture', 'Lung Lesion', 'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices',
]
# Findings used for the online ECG linear probe (checkpoint selection = their macro ROC-AUC):
# the heart-failure cluster with a direct ECG correlate. Cardiomegaly is the structural one
# (LVH voltage, axis, atrial enlargement); effusion and edema capture congestion / fluid overload.
# Each has >= 13% prevalence and they are only moderately correlated (r = 0.19-0.28).
PROBE_LABELS = ['Cardiomegaly', 'Pleural Effusion', 'Edema']


def split_file(setting: TrainSetting, data_dir=ECG_CXR_DATA_DIR):
    return os.path.join(data_dir, f'{setting.value}.csv')


def load_cxr_embeddings(dicom_ids, embeddings_dir=CXR_EMBEDDINGS_DIR):
    """Gather the stored RAD-DINO CLS embeddings for `dicom_ids`.

    Returns (features, found): features is a contiguous float16 tensor (len(dicom_ids), 768) held in
    RAM (rows of not-found ids are NaN), found a bool array marking ids that have a valid embedding.
    Only the requested rows are read from the memory-mapped store.
    """
    index_path = os.path.join(embeddings_dir, EMB_INDEX_FILE)
    if not os.path.isfile(index_path):
        raise FileNotFoundError(
            f'{index_path} not found. Run /opt/data/mimic-cxr/extract_cxr_embeddings.py first.')
    index = pd.read_csv(index_path, usecols=['row', 'dicom_id'])
    row_of = dict(zip(index['dicom_id'], index['row']))
    feats = np.load(os.path.join(embeddings_dir, EMB_FEATURES_FILE), mmap_mode='r')
    done = np.load(os.path.join(embeddings_dir, EMB_DONE_FILE), mmap_mode='r')

    rows = np.array([row_of.get(d, -1) for d in dicom_ids], dtype=np.int64)
    found = rows >= 0
    found[found] = done[rows[found]]
    out = np.full((len(dicom_ids), feats.shape[1]), np.nan, dtype=np.float16)
    if found.any():
        sel = rows[found]
        order = np.argsort(sel)  # sorted reads are much faster on a memmap
        gathered = np.empty((len(sel), feats.shape[1]), dtype=np.float16)
        gathered[order] = feats[sel[order]]
        out[found] = gathered
    return torch.from_numpy(out), found


def load_pairs(setting: TrainSetting, data_dir, max_time_diff_hours):
    df = pd.read_csv(split_file(setting, data_dir))
    if max_time_diff_hours is not None:
        df = df[df['time_diff_hours'] <= max_time_diff_hours]
    return df.sort_values(['cxr_study_id', 'time_diff_hours', 'ecg_study_id'])


class ECGCXRCLIPDataset(Dataset):
    """ECG <-> CXR contrastive pairs. One sample = one frontal CXR study, represented by its
    precomputed RAD-DINO CLS embedding (768-d).

    A CXR study can be matched to several ECGs inside the time window. During training a random
    one is drawn each time (natural augmentation, and each CXR appears once per epoch so a batch
    never holds the same image twice); for val/test the ECG closest in time is used.
    """

    def __init__(self, setting: TrainSetting, num_samples=None, ecg_augmentation=None,
                 data_dir=ECG_CXR_DATA_DIR, embeddings_dir=CXR_EMBEDDINGS_DIR, max_time_diff_hours=24):
        self.setting = setting
        self.num_samples = num_samples
        self.data_dir = data_dir
        self.max_time_diff_hours = max_time_diff_hours
        self.ecg_transform = ECGTransforms(augmentation=ecg_augmentation, setting=setting)
        self.embeddings_dir = embeddings_dir
        self.load_samples()
        self.print_summary()

    def load_samples(self):
        df = load_pairs(self.setting, self.data_dir, self.max_time_diff_hours)
        self.samples = [
            {
                'cxr_study_id': int(study_id),
                'cxr_dicom_id': g['cxr_dicom_id'].iloc[0],
                'ecg_paths': g['ecg_path'].tolist(),  # sorted: closest in time first
            }
            for study_id, g in df.groupby('cxr_study_id', sort=True)
        ]
        features, found = load_cxr_embeddings([s['cxr_dicom_id'] for s in self.samples], self.embeddings_dir)
        if not found.all():
            print(f'Warning: {int((~found).sum())} CXR studies have no precomputed embedding and are dropped.')
            self.samples = [s for s, f in zip(self.samples, found) if f]
        # one contiguous tensor (n_samples, 768), row i <-> self.samples[i]
        self.cxr_features = features[torch.from_numpy(found)]

    def print_summary(self):
        n_pairs = sum(len(s['ecg_paths']) for s in self.samples)
        print('--- ECGCXRCLIPDataset Summary ---')
        print(f'Source: {split_file(self.setting, self.data_dir)}')
        print(f'Setting: {self.setting.value}')
        print(f'Max |ECG-CXR| time diff: {self.max_time_diff_hours}h')
        print(f'CXR input: precomputed RAD-DINO features from {self.embeddings_dir}')
        print(f'CXR studies (samples): {len(self.samples)} | ECG-CXR pairs: {n_pairs}')
        print('---------------------------------')

    def __len__(self):
        if self.num_samples is not None and self.num_samples >= 0:
            return min(len(self.samples), self.num_samples)
        return len(self.samples)

    def load_and_transform_ecg(self, path):
        ecg = load_ecg(path)
        ecg = self.ecg_transform(ecg, sampling_rate=500, ecg_length_seconds=10)
        return torch.nan_to_num(ecg, nan=0.0)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        if self.setting == TrainSetting.TRAIN:
            ecg_path = random.choice(sample['ecg_paths'])
        else:
            ecg_path = sample['ecg_paths'][0]
        ecg = self.load_and_transform_ecg(ecg_path)
        cxr = self.cxr_features[idx].float()
        return {'ecg': ecg, 'cxr': cxr}


def chexpert_targets(values):
    """CheXpert -> probe targets: 1 positive, 0 negative/not mentioned, uncertain (-1) -> NaN (masked)."""
    t = torch.tensor(np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0))
    t[t == -1] = float('nan')
    return t


class ECGCXRLabelsDataset(Dataset):
    """ECG-only dataset for the online linear probe: predict CheXpert findings of the paired CXR
    from the ECG embedding. One sample per CXR study, using the ECG closest in time."""

    def __init__(self, setting: TrainSetting, num_samples=None, ecg_augmentation=None,
                 data_dir=ECG_CXR_DATA_DIR, max_time_diff_hours=24, labels=PROBE_LABELS, **_):
        self.setting = setting
        self.num_samples = num_samples
        self.data_dir = data_dir
        self.labels = list(labels)
        self.max_time_diff_hours = max_time_diff_hours
        self.ecg_transform = ECGTransforms(augmentation=ecg_augmentation, setting=setting)
        df = load_pairs(setting, data_dir, max_time_diff_hours).drop_duplicates('cxr_study_id', keep='first')
        if num_samples is not None and num_samples > 0:
            df = df.iloc[:num_samples]
        self.samples = df[['ecg_path', 'cxr_study_id'] + self.labels].to_dict(orient='records')
        self.print_summary()

    def print_summary(self):
        print('--- ECGCXRLabelsDataset Summary ---')
        print(f'Source: {split_file(self.setting, self.data_dir)}')
        print(f'Setting: {self.setting.value} | Samples: {len(self.samples)}')
        for lab in self.labels:
            v = np.array([s[lab] for s in self.samples], dtype=np.float32)
            print(f'  {lab:<28} pos {100 * np.mean(v == 1):5.1f}%  uncertain(masked) {100 * np.mean(v == -1):4.1f}%')
        print('-----------------------------------')

    def label_matrix(self):
        return torch.stack([chexpert_targets([s[lab] for lab in self.labels]) for s in self.samples])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        ecg = load_ecg(sample['ecg_path'])
        ecg = torch.nan_to_num(self.ecg_transform(ecg, sampling_rate=500, ecg_length_seconds=10), nan=0.0)
        return {'ecg': ecg, 'chexpert': chexpert_targets([sample[lab] for lab in self.labels])}


if __name__ == '__main__':
    labels_ds = ECGCXRLabelsDataset(TrainSetting.VALID)
    item = labels_ds[0]
    print({k: v.shape for k, v in item.items()}, item['chexpert'])
    try:
        clip_ds = ECGCXRCLIPDataset(TrainSetting.VALID)
        item = clip_ds[0]
        print({k: v.shape for k, v in item.items()})
    except FileNotFoundError as e:
        print(f'CLIP dataset not usable yet: {e}')
