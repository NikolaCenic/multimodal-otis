import pandas as pd
import os
import json
from datetime import datetime
import wfdb
from tqdm import tqdm
from ast import literal_eval
import torch
from typing import List
import numpy as np
import ecg_plot
import torch.nn.functional as F
from stence.stenosis_classification.clip.augmentations import ECGTransforms


DEFAULT_LEAD_ORDER = [ 'I','II','III','aVR','aVL','aVF','V1', 'V2', 'V3', 'V4', 'V5', 'V6']
def plot_ecg(ecg_data: torch.Tensor, fs: int, outfile: str, lead_order: List[str]=DEFAULT_LEAD_ORDER):
    '''
    Plot ecg data
    '''
    if isinstance(ecg_data, torch.Tensor):
        ecg_data = ecg_data.numpy()
    
    if len(ecg_data.shape) == 3 and ecg_data.shape[0] == 1:
        ecg_data = ecg_data[0]

    ecg_plot.plot(
        ecg_data, lead_index=lead_order, sample_rate=fs, columns=1
    )
    ecg_plot.save_as_png(outfile)


def format_ecg(ecg_data, pad, target_seq_len,normalize=True ):
    '''
    Format ecg data to have fixed length and check fs
    '''
    if len(ecg_data.shape) == 2:
        ecg_data = ecg_data[None, :, :]
    if ecg_data.shape[2] == 12:
        ecg_data = torch.tensor(ecg_data).moveaxis(1, 2).float()
    else:
        assert ecg_data.shape[1] == 12

    if ecg_data.shape[-1] == target_seq_len:
        pass  
    elif ecg_data.shape[-1] < target_seq_len:
        if pad == 'zeros':
            # not really used
            padding = torch.zeros((1, 12, target_seq_len - ecg_data.shape[-1])).float()
            ecg_data = torch.cat([ecg_data, padding], axis=-1)
        elif pad == 'interpolate':
            # used for lvef data beacuse it is 1, 12, 2500
            ecg_data = F.interpolate(
                ecg_data,
                size=target_seq_len,            
                mode="linear",
                align_corners=False
            )
    else:
        ecg_data = ecg_data[:, :, :target_seq_len]
        
    assert tuple(ecg_data.shape) == (1, 12, target_seq_len)
    if normalize:
        return ECGTransforms.normalize_ecg(ecg_data)
    else:
        if len(ecg_data.shape) == 3 and ecg_data.shape[0] == 1:
            ecg_data = ecg_data[0]
        return ecg_data