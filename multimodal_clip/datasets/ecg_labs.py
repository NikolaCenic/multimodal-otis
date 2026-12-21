import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from multimodal_clip.datasets.utils import TrainSetting, load_ecg
from multimodal_clip.datasets.augmentations import ECGTransforms

ECG_LAB_TESTS_DATA_FILES = {
    TrainSetting.TRAIN: '/opt/data/mimic/ecg-lab-test/splits_all_tests/train.csv',
    TrainSetting.TEST:  '/opt/data/mimic/ecg-lab-test/splits_all_tests/test.csv',
    TrainSetting.VALID: '/opt/data/mimic/ecg-lab-test/splits_all_tests/val.csv',
}

# 30 regression targets — all numeric lab values with >25% coverage in a 24h ECG window.
# Column names match what _build_label_map() produces in prepare_data.py --all-tests.
REGRESSION_LABS = [
    'Glucose (Blood)',
    'Hemoglobin (Blood)',
    'Creatinine (Blood)',
    'Potassium (Blood)',
    'Urea Nitrogen (Blood)',
    'Sodium (Blood)',
    'Chloride (Blood)',
    'Hematocrit (Blood)',
    'Anion Gap (Blood)',
    'Bicarbonate',
    'Platelet Count (Blood)',
    'White Blood Cells (Blood)',
    'MCH (Blood)',
    'MCHC (Blood)',
    'MCV (Blood)',
    'RDW',
    'Red Blood Cells',
    'Magnesium',
    'Phosphate',
    'Calcium, Total',
    'INR(PT) (Blood)',
    'PT (Blood)',
    'PTT (Blood)',
    'Troponin T',
    'Asparate Aminotransferase (AST)',
    'Alanine Aminotransferase (ALT)',
    'Bilirubin, Total (Blood)',
    'Alkaline Phosphatase (Blood)',
    'Creatine Kinase, MB Isoenzyme',
    'Lactate (Blood)',
]


# Right-skewed labs that get log1p before z-scoring. Narrow, roughly symmetric labs (sodium, chloride,
# MCHC, MCV, calcium, bicarbonate, ...) are z-scored on the raw scale.
LOG_LABS = {
    'Glucose (Blood)',
    'Creatinine (Blood)',
    'Urea Nitrogen (Blood)',
    'Platelet Count (Blood)',
    'White Blood Cells (Blood)',
    'RDW',
    'INR(PT) (Blood)',
    'PT (Blood)',
    'PTT (Blood)',
    'Troponin T',
    'Asparate Aminotransferase (AST)',
    'Alanine Aminotransferase (ALT)',
    'Bilirubin, Total (Blood)',
    'Alkaline Phosphatase (Blood)',
    'Creatine Kinase, MB Isoenzyme',
    'Lactate (Blood)',
}

# Raw lab values are clipped to these training-split quantiles before normalization.
CLIP_QUANTILES = (0.005, 0.995)

class ECGLabsDataset(Dataset):
    def __init__(self, setting: TrainSetting, num_samples=None, ecg_augmentation=None):
        self.num_samples = num_samples
        self.setting = setting
        self.ecg_transform = ECGTransforms(augmentation=ecg_augmentation, setting=setting)
        self.load_samples()
        self._compute_norm_stats()
        self.print_summary()

    def load_samples(self):
        df = pd.read_csv(ECG_LAB_TESTS_DATA_FILES[self.setting], usecols=['path'] + REGRESSION_LABS)
        if self.num_samples is not None and self.num_samples > 0:
            df = df.iloc[:self.num_samples]
        self.samples = df.to_dict(orient='records')

    def _compute_norm_stats(self):
        """Per-lab normalization stats from the training split, shared by all splits.

        Raw values are clipped to the training [CLIP_QUANTILES] range (removes unit/entry errors such as
        sodium ~0 or magnesium 160), log1p is applied only to skewed labs (LOG_LABS), then z-scored.
        """
        train_df = pd.read_csv(ECG_LAB_TESTS_DATA_FILES[TrainSetting.TRAIN], usecols=REGRESSION_LABS)
        lows, highs, means, stds = [], [], [], []
        for lab in REGRESSION_LABS:
            raw = pd.to_numeric(train_df[lab], errors='coerce').dropna().values
            raw = raw[raw >= 0]  # negative values are data errors
            if len(raw) == 0:
                lows.append(0.0); highs.append(float('inf')); means.append(0.0); stds.append(1.0)
                continue
            lo, hi = np.quantile(raw, CLIP_QUANTILES)
            vals = np.clip(raw, lo, hi)
            if lab in LOG_LABS:
                vals = np.log1p(vals)
            lows.append(float(lo))
            highs.append(float(hi))
            means.append(float(vals.mean()))
            stds.append(float(vals.std()) if len(vals) > 1 else 1.0)
        self.lab_lows = torch.tensor(lows, dtype=torch.float32)
        self.lab_highs = torch.tensor(highs, dtype=torch.float32)
        self.lab_means = torch.tensor(means, dtype=torch.float32)
        self.lab_stds = torch.tensor(stds, dtype=torch.float32).clamp(min=1e-6)
        self.log_mask = torch.tensor([lab in LOG_LABS for lab in REGRESSION_LABS])

    def print_summary(self):
        n = len(self.samples)
        print(f'--- ECGLabsDataset ({self.setting.value}) ---')
        print(f'  Source : {ECG_LAB_TESTS_DATA_FILES[self.setting]}')
        print(f'  Samples: {n}')
        print(f'  Targets: {len(REGRESSION_LABS)} regression labs')
        for lab in REGRESSION_LABS:
            vals = [s[lab] for s in self.samples if lab in s and not pd.isna(s[lab])]
            pct = 100 * len(vals) / n if n > 0 else 0.0
            print(f'    {lab:<45} {len(vals):>6} ({pct:.1f}%)')
        print('--------------------------------------------')

    def __len__(self):
        return len(self.samples)

    def load_and_transform_ecg(self, sample):
        ecg = load_ecg(sample['path'])
        return self.ecg_transform(ecg, sampling_rate=500, ecg_length_seconds=10)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        ecg = self.load_and_transform_ecg(sample)
        ecg = torch.nan_to_num(ecg, nan=0.0)

        # NaN values stay NaN — masked out in the loss function
        labs = torch.tensor(
            [float(sample.get(lab, float('nan'))) for lab in REGRESSION_LABS],
            dtype=torch.float32,
        )
        # Negative values are data errors; treat as NaN so they're masked in the loss
        labs[labs < 0] = float('nan')
        # clip to train quantiles -> log1p (skewed labs only) -> z-score; NaN propagates through all ops
        labs = torch.clamp(labs, min=self.lab_lows, max=self.lab_highs)
        labs = torch.where(self.log_mask, torch.log1p(labs), labs)
        labs = (labs - self.lab_means) / self.lab_stds

        return ecg, labs
