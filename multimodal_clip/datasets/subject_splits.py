"""
Fixed MIMIC val/test subjects, shared by every MIMIC dataset in this project.

The held-out subjects are the val and test subjects of the ECG-lab-test splits
(/opt/data/mimic/ecg-lab-test/splits_all_tests). They are stored once as
    /opt/data/mimic/subject_splits/val_subjects.csv
    /opt/data/mimic/subject_splits/test_subjects.csv
(one `subject_id` column each). Any subject in neither list belongs to train.

Create the lists (existing ones are kept unless --force is given):
    python -m multimodal_clip.datasets.subject_splits

Reuse them when splitting another dataset:
    from multimodal_clip.datasets.subject_splits import assign_subject_splits
    df['split'] = assign_subject_splits(df['subject_id'])
"""
import argparse
import os

import numpy as np
import pandas as pd

LAB_TEST_SPLITS_DIR = '/opt/data/mimic/ecg-lab-test/splits_all_tests'
SUBJECT_SPLITS_DIR = '/opt/data/mimic/subject_splits'
HELD_OUT_SPLITS = ('val', 'test')


def subjects_file(split, splits_dir=SUBJECT_SPLITS_DIR):
    return os.path.join(splits_dir, f'{split}_subjects.csv')


def create_held_out_subjects(source_dir=LAB_TEST_SPLITS_DIR, splits_dir=SUBJECT_SPLITS_DIR, force=False):
    """Extract the unique val/test subject ids from `source_dir`/{val,test}.csv and store them."""
    existing = [p for p in (subjects_file(s, splits_dir) for s in HELD_OUT_SPLITS) if os.path.exists(p)]
    if existing and not force:
        raise FileExistsError(f'{existing} already exist; pass --force to replace the held-out subjects.')
    subjects = {
        split: np.sort(pd.read_csv(os.path.join(source_dir, f'{split}.csv'), usecols=['subject_id'])['subject_id'].unique())
        for split in HELD_OUT_SPLITS
    }
    overlap = np.intersect1d(subjects['val'], subjects['test'])
    if len(overlap):
        raise ValueError(f'{len(overlap)} subjects are in both val and test of {source_dir}')
    os.makedirs(splits_dir, exist_ok=True)
    for split, ids in subjects.items():
        path = subjects_file(split, splits_dir)
        pd.DataFrame({'subject_id': ids}).to_csv(path, index=False)
        print(f'Saved {len(ids)} {split} subjects to {path}')


def load_held_out_subjects(splits_dir=SUBJECT_SPLITS_DIR):
    """Return {'val': set of subject ids, 'test': set of subject ids}."""
    held_out = {}
    for split in HELD_OUT_SPLITS:
        path = subjects_file(split, splits_dir)
        if not os.path.isfile(path):
            raise FileNotFoundError(f'{path} not found. Run: python -m multimodal_clip.datasets.subject_splits')
        held_out[split] = set(pd.read_csv(path)['subject_id'].astype(int))
    if held_out['val'] & held_out['test']:
        raise ValueError(f'Overlapping val and test subjects in {splits_dir}')
    return held_out


def assign_subject_splits(subject_ids, splits_dir=SUBJECT_SPLITS_DIR):
    """Map a Series of subject ids to 'val' / 'test' if held out, else 'train'."""
    subject_ids = subject_ids.astype(int)
    split = pd.Series('train', index=subject_ids.index)
    for name, ids in load_held_out_subjects(splits_dir).items():
        split[subject_ids.isin(ids)] = name
    return split


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-dir', default=LAB_TEST_SPLITS_DIR, help='Folder with the val.csv / test.csv to extract from.')
    parser.add_argument('--out-dir', default=SUBJECT_SPLITS_DIR)
    parser.add_argument('--force', action='store_true', help='Replace existing subject lists.')
    args = parser.parse_args()
    create_held_out_subjects(args.source_dir, args.out_dir, args.force)
