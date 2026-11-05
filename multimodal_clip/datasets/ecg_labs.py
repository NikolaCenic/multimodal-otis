import torch
from torch.utils.data import Dataset
import pandas as pd
from multimodal_clip.datasets.utils import TrainSetting, load_ecg
from multimodal_clip.datasets.augmentations import ECGTransforms

ECG_LAB_TESTS_DATA_FILES = {TrainSetting.TRAIN: '/opt/data/mimic/ecg-lab-test/splits/train.csv',
              TrainSetting.TEST: '/opt/data/mimic/ecg-lab-test/splits/test.csv',
              TrainSetting.VALID: '/opt/data/mimic/ecg-lab-test/splits/val.csv',
              }

LAB_TESTS = ['Lactate', 'Creatinine','Potassium','Troponin']

# Pre-computed statistics on the training set for log1p(labs) -> comes from /home/nikolac/multimodal-otis/multimodal_clip/datasets/compute_lab_stats.py
LAB_MEANS = torch.tensor([1.026585578918457, 0.8141258955001831, 1.6370255947113037, 0.18689259886741638], dtype=torch.float32)
LAB_STDS = torch.tensor([0.3641469180583954, 0.4098602831363678, 0.11989796161651611, 0.40635138750076294], dtype=torch.float32)

class ECGLabsDataset(Dataset):
    def __init__(self, setting:TrainSetting,num_samples=None, ecg_augmentation=None):
            self.num_samples = num_samples
            self.setting = setting
            self.ecg_transform = ECGTransforms(
                        augmentation=ecg_augmentation, setting=setting
                    )
            self.load_samples()
            self.print_summary()

    def print_summary(self):
        print(f"--- ECGLabsDataset Summary ---")
        print(f"Source: /opt/data/mimic/ecg-lab-test/splits/")
        print(f"Setting: {self.setting.value}")
        print(f"Paired Modalities: ECG, Labs")
        print(f"Dataset Size: {len(self.samples)}")
        ranges = {}
        for lab in LAB_TESTS:
            vals = [float(s[lab]) for s in self.samples if not pd.isna(s[lab])]
            if vals:
                ranges[lab] = [min(vals), max(vals)]
        print(f"Regression Range: {ranges}")
        print(f"------------------------------")

    def load_samples(self):
            df = pd.read_csv(ECG_LAB_TESTS_DATA_FILES[self.setting])
            if self.num_samples is not None:
                df = df.iloc[:self.num_samples]
            self.samples = df.to_dict(orient="records")
    def __len__(self):
            return len(self.samples)
    def load_and_transform_ecg(self, sample):
        ecg = load_ecg(sample['path'])
        return self.ecg_transform(ecg,sampling_rate=500 , ecg_length_seconds=10)    
    def __getitem__(self, idx):
            sample = self.samples[idx]
            # ecg: 12 leads, 5000 timepoints
            ecg = self.load_and_transform_ecg(sample) 
            # Fill NaNs in ECG with 0 to prevent loss corruption
            ecg = torch.nan_to_num(ecg, nan=0.0)
            
            labs = torch.tensor([float(sample[lab_test]) for lab_test in LAB_TESTS], dtype=torch.float32)
            
            # Apply normalization: log1p followed by Z-score standardization
            labs = (torch.log1p(labs) - LAB_MEANS) / LAB_STDS
            
            return ecg, labs

def plot_dataset_overview(dataset_cls, sample, save_path="ecg_labs_overview.png", task_name="Lab Value Prediction", task_type="Regression"):
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import numpy as np

    ecg, sample_labs = sample

    fig = plt.figure(figsize=(20, 25))
    fig.suptitle(f"Task: {task_name} ({task_type})", fontsize=24, y=0.98)
    
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.5, 1], hspace=0.2)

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
            
        if lead == 0:
            lab_text = " | ".join([f"{name}: {val:.2f}" for name, val in zip(LAB_TESTS, sample_labs.tolist())])
            ax.set_title(f"Normalized Sample Labs - {lab_text}")

    settings = [TrainSetting.TRAIN, TrainSetting.VALID, TrainSetting.TEST]
    dist_data = {lab: {s.value: [] for s in settings} for lab in LAB_TESTS}
    
    for s in settings:
        try:
            ds = dataset_cls(setting=s)
            for lab in LAB_TESTS:
                vals = [float(samp[lab]) for samp in ds.samples if not pd.isna(samp[lab])]
                dist_data[lab][s.value] = vals
        except Exception as e:
            print(f"Warning: Could not load {s.value} set: {e}")

    # Plot Distribution and Table for each lab
    gs_dist = gridspec.GridSpecFromSubplotSpec(len(LAB_TESTS), 2, subplot_spec=gs[1], width_ratios=[1.5, 1], hspace=0.4, wspace=0.2)
    
    for i, lab in enumerate(LAB_TESTS):
        # Histogram
        ax_hist = fig.add_subplot(gs_dist[i, 0])
        valid_vals = []
        for s in settings:
            if dist_data[lab][s.value]:
                valid_vals.extend(dist_data[lab][s.value])
        
        if valid_vals:
            bins = np.linspace(min(valid_vals), max(valid_vals), 20)
            for s in settings:
                if dist_data[lab][s.value]:
                    ax_hist.hist(dist_data[lab][s.value], bins=bins, alpha=0.5, label=s.value.capitalize())
            ax_hist.set_ylabel('Freq')
            if i == 0:
                ax_hist.set_title('Histograms (Raw Values)')
            if i == len(LAB_TESTS)-1:
                ax_hist.legend()
            ax_hist.set_xlabel(lab)

        # Table
        ax_tab = fig.add_subplot(gs_dist[i, 1])
        ax_tab.axis('off')
        cell_text = []
        for s in settings:
            arr = dist_data[lab][s.value]
            if arr:
                cell_text.append([len(arr), f"{np.min(arr):.2f}", f"{np.max(arr):.2f}", f"{np.mean(arr):.2f}", f"{np.std(arr):.2f}"])
            else:
                cell_text.append(["-", "-", "-", "-", "-"])
                
        cols = ["Count", "Min", "Max", "Mean", "Std"]
        rows = [s.value.capitalize() for s in settings]
        table = ax_tab.table(cellText=cell_text, rowLabels=rows, colLabels=cols, loc='center', cellLoc='center')
        table.scale(1, 1.5)
        table.set_fontsize(12)
        if i == 0:
            ax_tab.set_title('Statistics', pad=10)

    plt.savefig(save_path, bbox_inches='tight')
    print(f"Overview saved to {save_path}")

if __name__ == "__main__":
    dataset = ECGLabsDataset(TrainSetting.TEST, num_samples=5)
    sample = dataset[0]
    plot_dataset_overview(ECGLabsDataset, sample, save_path="ecg_labs_overview.png", task_name="Lab Value Prediction", task_type="Regression")
