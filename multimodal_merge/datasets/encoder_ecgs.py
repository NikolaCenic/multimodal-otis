"""ECGs that the CLIP encoders were trained on (no labels), for merging methods that need example inputs (RegMean)."""
import os

import pandas as pd
import torch
import wfdb
from torch.utils.data import Dataset

from multimodal_clip.datasets.ecg_angio import DATA_FILES as ANGIO_FILES, ECG_ANGIO_MATCH
from multimodal_clip.datasets.ecg_cxr import split_file as cxr_split_file
from multimodal_clip.datasets.ecg_echo import get_clip_ecg_echo_klinikum
from multimodal_clip.datasets.ecg_labs import ECG_LAB_TESTS_DATA_FILES
from multimodal_clip.datasets.utils import TrainSetting, klinikum_to_500hz, load_ecg
from multimodal_merge.datasets.ecg_tasks import ECG_TASKS_DIR, preprocess_ecg

TRAIN = TrainSetting.TRAIN
PATH_COLUMNS = ('ecg_path', 'ecg_filepath', 'ecg_file', 'ecg_filename', 'path')


def _csv_paths(csv):
    column = next((c for c in PATH_COLUMNS if c in pd.read_csv(csv, nrows=0).columns), None)
    if column is None:
        raise ValueError(f'{csv} has no ECG path column (one of {PATH_COLUMNS}).')
    return pd.read_csv(csv, usecols=[column])[column]


def _angio_paths():
    keys = pd.read_csv(ANGIO_FILES[TRAIN](0), usecols=['angio_key'])['angio_key']  # fold 0, as in the CLIP training
    match = pd.read_csv(ECG_ANGIO_MATCH, usecols=['angio_key', 'ecg_file'])
    return match.loc[match['angio_key'].isin(keys), 'ecg_file']


# Training split of each source
ECG_SOURCES = {
    'angio': _angio_paths,
    'cxr': lambda: _csv_paths(cxr_split_file(TRAIN)),
    'echo': lambda: _csv_paths(get_clip_ecg_echo_klinikum(TRAIN)),
    'lab': lambda: _csv_paths(ECG_LAB_TESTS_DATA_FILES[TRAIN]),
    'mimic': lambda: _csv_paths(os.path.join(ECG_TASKS_DIR, 'train.csv')),
}


def resolve_ecg_sources(gram_ecgs, modalities):
    """{encoder name: key of ECG_SOURCES or csv path}.

    gram_ecgs: 'own'   each encoder's own CLIP training ECGs, found from its name (starts with angio / cxr / echo / lab)
               'mimic' the MIMIC training ECGs of the disease tasks for every encoder
               dict    {encoder name: source or csv with an ECG path column}; encoders left out use 'own'
    """
    if isinstance(gram_ecgs, str) and gram_ecgs not in ('own', 'mimic'):
        raise ValueError(f"gram_ecgs must be 'own', 'mimic' or a dict, got {gram_ecgs!r}")
    given = {} if isinstance(gram_ecgs, str) else dict(gram_ecgs)
    if set(given) - set(modalities):
        raise ValueError(f'gram_ecgs has unknown encoders {sorted(set(given) - set(modalities))}, expected {modalities}')
    sources = {}
    for m in modalities:
        source = 'mimic' if gram_ecgs == 'mimic' else given.get(m)
        if source is None:
            source = next((s for s in ECG_SOURCES if m.lower().startswith(s)), None)
            if source is None:
                raise ValueError(f'No training ECGs known for encoder {m!r}. Set merge.gram_ecgs={{{m}: <source>}} with '
                                 f'one of {list(ECG_SOURCES)} or a csv path, or merge.gram_ecgs=mimic.')
        elif source not in ECG_SOURCES and not os.path.isfile(source):
            raise ValueError(f'gram_ecgs for {m!r}: {source!r} is neither one of {list(ECG_SOURCES)} nor a csv file.')
        sources[m] = source
    return sources


class EncoderECGDataset(Dataset):
    """A fixed random subset of the unique ECGs of a source, as (12, 5000) tensors."""

    def __init__(self, source, num_samples=None, preprocess=True):
        paths = ECG_SOURCES[source]() if source in ECG_SOURCES else _csv_paths(source)
        paths = paths.dropna().drop_duplicates()
        if num_samples is not None and 0 < num_samples < len(paths):
            paths = paths.sample(num_samples, random_state=0)
        self.paths = paths.tolist()
        self.preprocess = preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        if path.endswith('.pt'):
            ecg = load_ecg(path)
            if '/klinikum/' in path:
                ecg = klinikum_to_500hz(ecg)
        else:  # WFDB record (angio)
            signal, meta = wfdb.rdsamp(path)
            if meta['fs'] != 500:
                raise ValueError(f'{path} is sampled at {meta["fs"]} Hz, expected 500 Hz.')
            ecg = torch.from_numpy(signal).T
        return preprocess_ecg(ecg) if self.preprocess else torch.nan_to_num(ecg[:, :5000].float())
