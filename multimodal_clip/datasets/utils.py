from enum import Enum
import torch
from scipy.signal import resample_poly


class TrainSetting(str, Enum):
    TEST = 'test'
    TRAIN= 'train'
    VALID = 'val'
    
def load_ecg(ecg_filename):
    if ecg_filename.endswith('.pt'):
        ecg = torch.load(ecg_filename)
    assert ecg.shape[0] == 12 or ecg.shape[1] == 12
    if ecg.shape[1] == 12:
        ecg = ecg.T
    return ecg


def klinikum_to_500hz(ecg):
    """Klinikum ECGs (12, L) with more than 5000 samples are 1000 Hz, although their WFDB headers say 500 Hz.

    Checked against the RR interval measured by the ECG machine (.des files). About half of the ECGs are 1000 Hz.
    """
    if ecg.shape[1] <= 5000:
        return ecg
    return torch.from_numpy(resample_poly(ecg.numpy(), 1, 2, axis=1).copy())
