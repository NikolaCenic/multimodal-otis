"""
Collect paired ECG <-> chest X-ray (CXR) data from MIMIC-IV-ECG and MIMIC-CXR.

Mirrors /opt/data/mimic/ecg-lab-test/prepare_data.py: one pass that builds an
`all.csv`, then a patient-level train/val/test split written next to it.

Matching rules
--------------
1. ECGs come from MIMIC-IV-ECG `record_list.csv` (ecg_time); only ECGs whose
   preprocessed tensor exists in /opt/data/mimic/ecg/processed/p{subject}_s{study}.pt
   are kept.
2. CXRs come from `mimic-cxr-2.0.0-metadata.csv.gz`. Acquisition time is
   StudyDate + StudyTime. Only frontal images (PA / AP) are kept, and one image
   per CXR study is chosen (PA preferred over AP, then the largest image).
3. MIMIC-IV-ECG and MIMIC-CXR share the MIMIC-IV per-patient date shift, so the
   two timestamps can be compared directly. A pair is (ECG, CXR study) of the
   same subject_id with |ecg_time - cxr_time| <= --max-hours (default 24h, the
   same window used for the ECG-lab-test pairs). Every pair inside the window is
   kept together with its time difference; the dataset class decides how to
   sample from them (closest ECG for eval, random ECG in window for training).
4. CheXpert labels (mimic-cxr-2.0.0-chexpert.csv.gz) are attached per CXR study
   as a CXR-side target for linear-probe evaluation of the ECG encoder.

Splits
------
Patient-level 70/15/15. Subjects that are already in the ECG-lab-test splits
(/opt/data/mimic/ecg-lab-test/splits_all_tests) keep that assignment, so an ECG
encoder pretrained on ECG-CXR never sees lab-test val/test patients. Remaining
subjects are shuffled (seed 42) and split 70/15/15.

Usage
-----
    python -m multimodal_clip.datasets.prepare_ecg_cxr_data            # default 24h
    python -m multimodal_clip.datasets.prepare_ecg_cxr_data --max-hours 6 --out-dir /opt/data/mimic/ecg-cxr/splits_6h
"""
import argparse
import os

import numpy as np
import pandas as pd

ECG_RECORDS = '/opt/data/mimic/ecg/raw/record_list.csv'
READY_ECGS = '/opt/data/mimic/ecg/processed'
CXR_META = '/opt/data/mimic/cxr/mimic-cxr-2.0.0-metadata.csv.gz'
CXR_CHEXPERT = '/opt/data/mimic/cxr/mimic-cxr-2.0.0-chexpert.csv.gz'
PATIENTS = '/opt/data/mimic/hosp/patients.csv.gz'
LAB_TEST_SPLITS_DIR = '/opt/data/mimic/ecg-lab-test/splits_all_tests'
DEFAULT_OUT_DIR = '/opt/data/mimic/ecg-cxr/splits'

FRONTAL_VIEWS = {'PA': 0, 'AP': 1}  # value = preference rank
CHEXPERT_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Enlarged Cardiomediastinum',
    'Fracture', 'Lung Lesion', 'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices',
]
SPLITS = ('train', 'val', 'test')


def cxr_relative_path(subject_id, study_id, dicom_id):
    """Path inside a MIMIC-CXR-JPG root: files/p10/p10000032/s50414267/<dicom>.jpg"""
    s = str(int(subject_id))
    return f'files/p{s[:2]}/p{s}/s{int(study_id)}/{dicom_id}.jpg'


def load_ecgs():
    print('Loading ECG records...')
    ecg = pd.read_csv(ECG_RECORDS, usecols=['subject_id', 'study_id', 'ecg_time'])
    ecg['ecg_time'] = pd.to_datetime(ecg['ecg_time'])
    ecg['ecg_path'] = [os.path.join(READY_ECGS, f'p{s}_s{st}.pt') for s, st in zip(ecg.subject_id, ecg.study_id)]
    available = set(os.listdir(READY_ECGS))
    has_file = ecg['ecg_path'].map(lambda p: os.path.basename(p) in available)
    print(f'  ECGs: {len(ecg)} records, {has_file.sum()} with a preprocessed tensor')
    ecg = ecg[has_file].rename(columns={'study_id': 'ecg_study_id'})
    return ecg


def load_frontal_cxrs():
    print('Loading CXR metadata...')
    meta = pd.read_csv(CXR_META, usecols=['dicom_id', 'subject_id', 'study_id', 'ViewPosition',
                                          'Rows', 'Columns', 'StudyDate', 'StudyTime'])
    meta = meta[meta['ViewPosition'].isin(FRONTAL_VIEWS.keys())].copy()
    # StudyTime is HHMMSS(.fff) stored as float
    hhmmss = meta['StudyTime'].map(lambda t: f'{int(float(t)):06d}')
    meta['cxr_time'] = pd.to_datetime(meta['StudyDate'].astype(str) + hhmmss, format='%Y%m%d%H%M%S')
    meta['view_rank'] = meta['ViewPosition'].map(FRONTAL_VIEWS)
    meta['n_pixels'] = meta['Rows'] * meta['Columns']
    # One image per study: PA before AP, then highest resolution
    meta = (meta.sort_values(['study_id', 'view_rank', 'n_pixels'], ascending=[True, True, False])
                .drop_duplicates('study_id'))
    meta['cxr_path'] = [cxr_relative_path(s, st, d) for s, st, d in zip(meta.subject_id, meta.study_id, meta.dicom_id)]
    meta = meta.rename(columns={'study_id': 'cxr_study_id', 'dicom_id': 'cxr_dicom_id', 'ViewPosition': 'cxr_view'})
    print(f'  Frontal CXR studies: {len(meta)} ({meta.subject_id.nunique()} subjects)')
    return meta[['subject_id', 'cxr_study_id', 'cxr_dicom_id', 'cxr_view', 'cxr_time', 'cxr_path']]


def attach_chexpert(pairs):
    chex = pd.read_csv(CXR_CHEXPERT).rename(columns={'study_id': 'cxr_study_id'})
    chex = chex[['subject_id', 'cxr_study_id'] + CHEXPERT_LABELS]
    return pairs.merge(chex, on=['subject_id', 'cxr_study_id'], how='left')


def match(ecg, cxr, max_hours):
    print(f'Matching ECG and CXR of the same subject within +/-{max_hours}h...')
    pairs = ecg.merge(cxr, on='subject_id')
    signed = (pairs['ecg_time'] - pairs['cxr_time']).dt.total_seconds() / 3600.0
    pairs['ecg_minus_cxr_hours'] = signed
    pairs['time_diff_hours'] = signed.abs()
    pairs = pairs[pairs['time_diff_hours'] <= max_hours].copy()
    # rank of the ECG among all ECGs matched to the same CXR (0 = closest in time)
    pairs = pairs.sort_values(['cxr_study_id', 'time_diff_hours', 'ecg_study_id'])
    pairs['ecg_rank_for_cxr'] = pairs.groupby('cxr_study_id').cumcount()
    return pairs.reset_index(drop=True)


def assign_splits(pairs, seed=42):
    """Patient-level split; reuse ECG-lab-test assignments where a subject already has one."""
    subject_split = {}
    for split in SPLITS:
        path = os.path.join(LAB_TEST_SPLITS_DIR, f'{split}.csv')
        if os.path.isfile(path):
            for s in pd.read_csv(path, usecols=['subject_id'])['subject_id'].unique():
                subject_split[int(s)] = split
    subjects = pairs['subject_id'].unique()
    reused = sum(int(s) in subject_split for s in subjects)
    rng = np.random.RandomState(seed)
    new_subjects = rng.permutation([s for s in subjects if int(s) not in subject_split])
    n_test = int(len(new_subjects) * 0.15)
    n_val = int(len(new_subjects) * 0.15)
    for i, s in enumerate(new_subjects):
        subject_split[int(s)] = 'test' if i < n_test else ('val' if i < n_test + n_val else 'train')
    print(f'  Subjects: {len(subjects)} ({reused} reuse the lab-test split, {len(new_subjects)} newly assigned)')
    pairs['split'] = pairs['subject_id'].map(lambda s: subject_split[int(s)])
    return pairs


def summarize(pairs, out_dir):
    lines = ['# MIMIC ECG-CXR pairs', '']
    lines.append('| split | pairs | ECGs | CXR studies | subjects | median dt (h) |')
    lines.append('|---|---|---|---|---|---|')
    for split in SPLITS + ('all',):
        d = pairs if split == 'all' else pairs[pairs.split == split]
        lines.append(f'| {split} | {len(d)} | {d.ecg_study_id.nunique()} | {d.cxr_study_id.nunique()} | '
                     f'{d.subject_id.nunique()} | {d.time_diff_hours.median():.2f} |')
    closest = pairs[pairs.ecg_rank_for_cxr == 0]
    lines += ['', 'CXR studies by time to closest ECG:', '']
    for h in [1, 2, 6, 12, 24]:
        lines.append(f'- <= {h}h: {(closest.time_diff_hours <= h).sum()}')
    lines += ['', 'CheXpert prevalence on unique CXR studies (1 = positive, -1 = uncertain):', '',
              '| label | positive % | uncertain % | not mentioned % |', '|---|---|---|---|']
    for lab in CHEXPERT_LABELS:
        v = closest[lab]
        lines.append(f'| {lab} | {100 * (v == 1).mean():.1f} | {100 * (v == -1).mean():.1f} | {100 * v.isna().mean():.1f} |')
    lines += ['', f"Views: {closest.cxr_view.value_counts().to_dict()}"]
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(text + '\n')


def prepare(max_hours, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    all_path = os.path.join(out_dir, 'all.csv')
    if os.path.isfile(all_path):
        print(f'{all_path} already exists, re-splitting from it.')
        pairs = pd.read_csv(all_path, parse_dates=['ecg_time', 'cxr_time'])
    else:
        pairs = match(load_ecgs(), load_frontal_cxrs(), max_hours)
        pairs = attach_chexpert(pairs)
        patients = pd.read_csv(PATIENTS, usecols=['subject_id', 'gender', 'anchor_age'])
        pairs = pairs.merge(patients, on='subject_id', how='left')
        pairs.to_csv(all_path, index=False)
        print(f'Saved {len(pairs)} pairs to {all_path}')

    pairs = assign_splits(pairs)
    for split in SPLITS:
        d = pairs[pairs.split == split]
        assert set(d.subject_id).isdisjoint(set(pairs[pairs.split != split].subject_id))
        d.to_csv(os.path.join(out_dir, f'{split}.csv'), index=False)
    print('Subject-level split check passed: no subject in more than one split.')
    summarize(pairs, out_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-hours', type=float, default=24.0, help='Max |ECG time - CXR time| in hours.')
    parser.add_argument('--out-dir', default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    prepare(args.max_hours, args.out_dir)
