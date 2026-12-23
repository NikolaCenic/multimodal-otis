import os
import sys
import cv2
import numpy as np
import torch
import pandas as pd
from torch.utils.data import Dataset
from multimodal_clip.datasets.utils import TrainSetting, klinikum_to_500hz, load_ecg
from multimodal_clip.datasets.augmentations import ECGTransforms
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../echo2ecg')))
from echo.utils.load_video import loadvideo_decord
from torch.nn.utils.rnn import pad_sequence
from util.echoprime import ECHOPRIME_MEAN, ECHOPRIME_STD, crop_and_scale

def get_clip_ecg_echo_klinikum(setting:TrainSetting):
    if setting == TrainSetting.TRAIN:
        setting_str = 'pretrain'
    else:
        setting_str = setting.value
    return f'/opt/data/echo-ecg/klinikum/ecg-echo/processed/{setting_str}/paired_ecg_echo_n2n.csv'

def get_clip_echo_embeddings(setting: TrainSetting):
    if setting == TrainSetting.TRAIN:
        setting_str = 'pretrain'
    else:
        setting_str = setting.value
    return f'/opt/data/echo-ecg/klinikum/echo/embeddings/echoprime_echo_embeddings_unnorm_groupby_study_{setting_str}.pt'

def get_lvef_ecg_echo_klinikum(setting:TrainSetting):
    return f'/opt/data/echo-ecg/klinikum/ecg-echo/lvef_classification/{setting.value}.csv'

def load_echo(path, num_frames=16, sampling_rate=2, img_size=224):
    out = loadvideo_decord(path, 'val', sampling_rate, num_frames, repeat_or_pad='pad')
    echo = out['video']
    echo = np.array(echo)
    echo_augm = np.zeros((len(echo), img_size, img_size, 3))
    for i in range(len(echo_augm)):
        echo_augm[i] = crop_and_scale(echo[i], res=(img_size, img_size))

    echo_augm = torch.from_numpy(echo_augm).float()
    echo_augm = echo_augm.permute(0, 3, 1, 2)
    # normalize
    echo_augm.sub_(ECHOPRIME_MEAN.view(1, 3, 1, 1)).div_(ECHOPRIME_STD.view(1, 3, 1, 1))

    return echo_augm


class ECGEchoCLIPDataset(Dataset):
    def __init__(self, setting:TrainSetting, num_samples=None, ecg_augmentation=None):
        self.num_samples = num_samples
        self.setting = setting
        self.ecg_transform = ECGTransforms(
                                augmentation=ecg_augmentation, setting=setting
                            )
        self.data_file =  get_clip_ecg_echo_klinikum(self.setting)
        self.echo_embeddings_path = get_clip_echo_embeddings(self.setting)
        self.load_samples()
        self.print_summary()

    
    def load_samples(self):
        df = pd.read_csv(self.data_file)
        self.echo_features = torch.load(self.echo_embeddings_path, map_location='cpu')
        
        for (echo_study_id, _), group in df.groupby(['echo_study_id', 'ecg_filepath']):
            assert len(group) == len(self.echo_features[echo_study_id]), f'{len(group)}, {len(self.echo_features[echo_study_id])}'
        cols = ['ecg_filepath', 'echo_study_id']
        self.samples = df[cols].drop_duplicates().to_dict(orient="records")

    def print_summary(self):
        print(f"--- ECGEchoDataset Summary ---")
        print(f"Source: {self.data_file}")
        print(f"Setting: {self.setting.value}")
        print(f"Paired Modalities: ECG, Echo")
        print(f"Dataset Size: {len(self.samples)}")
        print(f"------------------------------")

    def __len__(self):
        if self.num_samples >= 0:
            return min(len(self.samples), self.num_samples)        
        return len(self.samples)
    
    def load_and_transform_ecg(self, path):
        ecg = klinikum_to_500hz(load_ecg(path))
        return self.ecg_transform(ecg,sampling_rate=500 , ecg_length_seconds=10) 
    
    @staticmethod
    def collate_fn_(batch):
            ecg = torch.stack([s['ecg'] for s in batch]).float()
            num_echo_views = [len(s['echo']) for s in batch]
            max_len = max(s['echo'].shape[0] for s in batch)

            echo = torch.stack([
                torch.cat([
                    s['echo'],
                    torch.zeros(max_len - len(s['echo']), s['echo'].shape[1])
                ], dim=0)
                for s in batch
            ]).float()
            return {
                'ecg':ecg,
                'echo':echo,
                'num_views':num_echo_views,
            }
    def __getitem__(self, idx):
        sample = self.samples[idx]
        ecg = self.load_and_transform_ecg(sample['ecg_filepath'])
        echo_features = self.echo_features[sample['echo_study_id']]

        return {'ecg':ecg,
                'echo':echo_features,
                }


    
class ECGLVEFDataset(Dataset):
    def __init__(self, setting:TrainSetting, num_samples=None, ecg_augmentation=None):
            self.num_samples = num_samples
            self.setting = setting
            self.ecg_transform = ECGTransforms(
                                    augmentation=ecg_augmentation, setting=setting
                                )
            self.data_file =  get_lvef_ecg_echo_klinikum(self.setting)
            self.load_samples()
            self.print_summary()
    
        
    def load_samples(self):
        self.samples = pd.read_csv(self.data_file).to_dict(orient="records")
    
    
    def __len__(self):
            return len(self.samples)
        
    def load_and_transform_ecg(self, path):
            ecg = klinikum_to_500hz(load_ecg(path))
            return self.ecg_transform(ecg,sampling_rate=500 , ecg_length_seconds=10) 
    def print_summary(self):
        print(f"--- ECGLVEFDataset Summary ---")
        print(f"Source: {self.data_file}")
        print(f"Setting: {self.setting.value}")
        print(f"Dataset Size: {len(self.samples)}")
        print(f"------------------------------")
        labels = [s['lvef_class'] for s in self.samples]
        dist = {k: labels.count(k) for k in set(labels)}
        print(f"Binary Distribution: {dist}")
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        ecg = self.load_and_transform_ecg(sample['ecg_filename'])
        return {'ecg':ecg,
                'lvef_raw':sample['lvef_raw'],
                'lvef_class':sample['lvef_class']
                }



def plot_dataset_overview(dataset_cls, sample, save_path="ecg_echo_overview.png", task_name="LVEF Classification", task_type="Binary"):
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import numpy as np

    ecg = sample['ecg']
    

    fig = plt.figure(figsize=(20, 30))
    fig.suptitle(f"Task: {task_name} ({task_type})", fontsize=24, y=0.97)
    
    gs = gridspec.GridSpec(2, 1, height_ratios=[1, 1], hspace=0.3)

    # Plot 12-lead ECG
    gs_ecg = gridspec.GridSpecFromSubplotSpec(12, 1, subplot_spec=gs[0], hspace=0)
    ecg_np = ecg.numpy() if hasattr(ecg, 'numpy') else ecg
    for lead in range(12):
        ax = fig.add_subplot(gs_ecg[lead, 0])
        ax.plot(ecg_np[lead], linewidth=2.0)
        ax.set_ylabel(f"L{lead+1}")
        ax.set_yticks([-2.5, 0, 2.5, 5])
        ax.margins(x=0)
        if lead < 11:
            ax.set_xticks([])


    settings = [TrainSetting.TRAIN, TrainSetting.VALID, TrainSetting.TEST]
    dist_data = {}
    if dataset_cls == ECGLVEFDataset:
        for s in settings:
            try:
                ds = dataset_cls(setting=s, num_samples=None)
                labels = [samp['lvef_class'] for samp in ds.samples]
                dist_data[s.value] = {k: labels.count(k) for k in set(labels)}
            except Exception as e:
                print(f"Warning: Could not load {s.value} set: {e}")
    elif dataset_cls == ECGEchoCLIPDataset:
        for s in settings:
            try:
                ds = dataset_cls(setting=s, num_samples=None)
                count = len(ds.samples)
                dist_data[s.value] = {"Paired Samples": count}
            except Exception as e:
                print(f"Warning: Could not load {s.value} set: {e}")

    # Plot Distribution and Table
    gs_dist = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.5, 1], wspace=0.3)
    ax_bar = fig.add_subplot(gs_dist[0])
    ax_tab = fig.add_subplot(gs_dist[1])
    
    if dist_data:
        classes = sorted(list(dist_data.get(settings[0].value, {}).keys()))
        if not classes:
            classes = sorted(list(dist_data[list(dist_data.keys())[0]].keys()))
        x = np.arange(len(settings))
        width = 0.8 / max(1, len(classes))
        
        for i, cls in enumerate(classes):
            counts = [dist_data.get(s.value, {}).get(cls, 0) for s in settings]
            offset = (i - len(classes)/2 + 0.5) * width
            label = f'Class {cls}' if dataset_cls == ECGLVEFDataset else cls
            ax_bar.bar(x + offset, counts, width, label=label)

        ax_bar.set_ylabel('Counts')
        ax_bar.set_title('Dataset Distribution')
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels([s.value.capitalize() for s in settings])
        ax_bar.legend()

        cell_text = []
        for s in settings:
            row = [dist_data.get(s.value, {}).get(cls, 0) for cls in classes]
            row.append(sum(row))
            cell_text.append(row)
        
        cols = [(f'Class {cls}' if dataset_cls == ECGLVEFDataset else cls) for cls in classes] + ['Total']
        rows = [s.value.capitalize() for s in settings]
        
        ax_tab.axis('off')
        table = ax_tab.table(cellText=cell_text, rowLabels=rows, colLabels=cols, loc='center', cellLoc='center')
        table.scale(1, 2)
        table.set_fontsize(14)
        ax_tab.set_title('Dataset Counts', pad=20)

    plt.savefig(save_path, bbox_inches='tight')
    print(f"Overview saved to {save_path}")

if __name__ == "__main__":
    dataset1 = ECGEchoCLIPDataset(setting=TrainSetting.TRAIN)
    dataset2 = ECGLVEFDataset(setting=TrainSetting.TRAIN)
    
    plot_dataset_overview(ECGEchoCLIPDataset, dataset1[0], save_path="ecg_echo_clip_overview.png", task_name="LVEF Classification", task_type="Binary")
    plot_dataset_overview(ECGLVEFDataset, dataset2[0], save_path="ecg_lvef_overview.png", task_name="LVEF Classification", task_type="Binary")
        
