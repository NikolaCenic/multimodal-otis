from enum import Enum
import torch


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