import os
import torch
from torch.utils.data import Dataset
from multimodal_clip.datasets.utils import TrainSetting
from typing import Optional
UKBB_DIR = '/vol/space/projects/ukbb'
UKBB_ECG_PROJECT = os.path.join(UKBB_DIR, 'projects', 'ecg')
UKBB_CMRS = '/u/home/cen/ukbb_cmr'


class ECGCMRDataset(Dataset):
    def __init__(self, setting: TrainSetting, num_samples: Optional[int] = -1, task: Optional[str] = 'LVM_regression_div300'):
        """
        Args:
            setting (TrainSetting): Dataset split ('train', 'val', or 'test').
            num_samples (int, optional): Optional cap on dataset length. Defaults to -1 (all).
            task (str, optional): Downstream task name (e.g., 'LVM_regression_div300', 'CAD_all', 'BMI', 'diabetes_all').
                                  If provided, labels will be loaded. Defaults to 'LVM_regression_div300'.
        """
        self.setting = setting
        self.task = task
        self.num_samples = num_samples

        # Load aligned ECGs, CMRs, IDs, and labels for this split (1-to-1 indexed)
        self.ecgs = torch.load(
            f'{UKBB_ECG_PROJECT}/ecgs_{setting.value}_ecg_imaging_noBase_gn.pt',
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        self.cmrs = torch.load(
            f'{UKBB_CMRS}/cmrs_{setting.value}_ecg_imaging_16_frames_middle_slice.pt',
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        raw_ecg_ids = torch.load(
            f'{UKBB_ECG_PROJECT}/ids_{setting.value}_ecg_imaging.pt',
            weights_only=False,
        )
        raw_labels = (
            torch.load(
                f'{UKBB_ECG_PROJECT}/labelsOneHot/labels_{setting.value}_{task}.pt',
                map_location="cpu",
                weights_only=True,
            )
            if task is not None
            else None
        )

        assert len(self.ecgs) == len(self.cmrs) == len(raw_ecg_ids), (
            "Mismatch between ecg, cmr, and id lengths"
        )
        if raw_labels is not None:
            assert len(raw_labels) == len(self.ecgs), "Mismatch between labels and ecg data lengths"

        # Filter invalid/missing regression labels (e.g. 0.0 LVM sentinels)
        is_lvm_regression = task is not None and 'lvm_regression' in task.lower()
        if raw_labels is not None:
            valid_mask = ~torch.isnan(raw_labels).any(dim=-1) if raw_labels.ndim > 1 else ~torch.isnan(raw_labels)
            if is_lvm_regression:
                pos_mask = (raw_labels > 0).all(dim=-1) if raw_labels.ndim > 1 else (raw_labels > 0)
                valid_mask = valid_mask & pos_mask
            self.valid_indices = valid_mask.nonzero(as_tuple=True)[0].tolist()
            self.labels = raw_labels[self.valid_indices]
        else:
            self.valid_indices = list(range(len(raw_ecg_ids)))
            self.labels = None

        self.ecg_ids = [int(raw_ecg_ids[i]) for i in self.valid_indices]

        self.print_summary()

    def print_summary(self):
        print(f"--- ECGCMRDataset Summary ---")
        print(f"Source ECGs/Labels: {UKBB_ECG_PROJECT}")
        print(f"Source CMRs: {UKBB_CMRS}")
        print(f"Setting: {self.setting.value}")
        print(f"Paired Modalities: ECG, CMR")
        print(f"Dataset Size: {len(self)} (total matched: {len(self.valid_indices)})")
        if self.labels is not None and self.labels.is_floating_point():
            print(f"Regression Range: [{self.labels.min():.2f}, {self.labels.max():.2f}]")
        print(f"-----------------------------")

    def __len__(self):
        if self.num_samples is not None and self.num_samples > 0:
            return min(len(self.valid_indices), self.num_samples)
        return len(self.valid_indices)

    def __getitem__(self, idx):
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range for dataset of length {len(self)}")
        raw_idx = self.valid_indices[idx]
        ecg = self.ecgs[raw_idx]
        cmr = self.cmrs[raw_idx].float()
        item = {'ecg': ecg, 'cmr': cmr, 'id': self.ecg_ids[idx]}
        if self.labels is not None:
            item['label'] = self.labels[idx]
        return item

def plot_dataset_overview(dataset_cls, sample, save_path="ecg_cmr_overview.png", task_name="LVM Regression", task_type="Regression"):
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import numpy as np

    fig = plt.figure(figsize=(20, 40))
    fig.suptitle(f"Task: {task_name} ({task_type})", fontsize=24, y=0.97)
    
    gs = gridspec.GridSpec(3, 1, height_ratios=[1, 1.5, 1], hspace=0.3)

    # Plot 12-lead ECG
    ecg =  sample['ecg']
    cmr =  sample['cmr']
    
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

    # Plot CMR
    cmr_np = cmr.numpy() if hasattr(cmr, 'numpy') else cmr
    if cmr_np.shape[0] == 3: # 3 channels/frames
        gs_cmr = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1])
        for i in range(3):
            ax = fig.add_subplot(gs_cmr[i])
            ax.imshow(cmr_np[i], cmap='gray')
            ax.axis('off')
            ax.set_title(f"Slice {i+1}")
    else:
        ax = fig.add_subplot(gs[1])
        ax.imshow(cmr_np[0], cmap='gray')
        ax.axis('off')

    settings = [TrainSetting.TRAIN, TrainSetting.VALID, TrainSetting.TEST]
    is_regression = "regression" in task_name.lower()
    
    if is_regression:
        gs_dist = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[2], width_ratios=[1, 1, 1, 1.5], wspace=0.3)
        dist_data = {}
        for s in settings:
            try:
                ds = dataset_cls(setting=s, task=task_name)
                if ds.labels is not None:
                    dist_data[s.value] = ds.labels.numpy()
            except Exception as e:
                print(f"Warning: Could not load {s.value} set: {e}")
                
        for i, s in enumerate(settings):
            if s.value in dist_data:
                ax_hist = fig.add_subplot(gs_dist[i])
                ax_hist.hist(dist_data[s.value], bins=20, color='skyblue', edgecolor='black')
                ax_hist.set_title(s.value.capitalize())
                ax_hist.set_xlabel('Value')
                if i == 0:
                    ax_hist.set_ylabel('Frequency')
                    
        ax_tab = fig.add_subplot(gs_dist[3])
        ax_tab.axis('off')
        cell_text = []
        for s in settings:
            if s.value in dist_data:
                arr = dist_data[s.value]
                cell_text.append([len(arr), f"{np.min(arr):.2f}", f"{np.max(arr):.2f}", f"{np.mean(arr):.2f}", f"{np.std(arr):.2f}"])
            else:
                cell_text.append(["-", "-", "-", "-", "-"])
                
        cols = ["Count", "Min", "Max", "Mean", "Std"]
        rows = [s.value.capitalize() for s in settings]
        table = ax_tab.table(cellText=cell_text, rowLabels=rows, colLabels=cols, loc='center', cellLoc='center')
        table.scale(1, 2)
        table.set_fontsize(14)
        ax_tab.set_title('Dataset Statistics', pad=20)
    else:
        gs_dist = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], width_ratios=[1.5, 1], wspace=0.3)
        ax_bar = fig.add_subplot(gs_dist[0])
        ax_tab = fig.add_subplot(gs_dist[1])
        
        dist_data = {}
        for s in settings:
            try:
                ds = dataset_cls(setting=s, task=task_name)
                if ds.labels is not None:
                    if ds.labels.ndim > 1:
                        labels = ds.labels.argmax(dim=1).tolist()
                    else:
                        labels = ds.labels.tolist()
                    dist_data[s.value] = {k: labels.count(k) for k in set(labels)}
            except Exception as e:
                print(f"Warning: Could not load {s.value} set: {e}")
                
        if dist_data:
            classes = sorted(list(dist_data.get(settings[0].value, {}).keys()))
            if not classes:
                classes = sorted(list(dist_data[list(dist_data.keys())[0]].keys()))
            x = np.arange(len(settings))
            width = 0.8 / max(1, len(classes))
            
            for i, cls in enumerate(classes):
                counts = [dist_data.get(s.value, {}).get(cls, 0) for s in settings]
                offset = (i - len(classes)/2 + 0.5) * width
                ax_bar.bar(x + offset, counts, width, label=f'Class {cls}')

            ax_bar.set_ylabel('Counts')
            ax_bar.set_title(f'ECG-CMR {task_name} Distribution')
            ax_bar.set_xticks(x)
            ax_bar.set_xticklabels([s.value.capitalize() for s in settings])
            ax_bar.legend()

            cell_text = []
            for s in settings:
                row = [dist_data.get(s.value, {}).get(cls, 0) for cls in classes]
                row.append(sum(row))
                cell_text.append(row)
            
            cols = [f'Class {cls}' for cls in classes] + ['Total']
            rows = [s.value.capitalize() for s in settings]
            
            ax_tab.axis('off')
            table = ax_tab.table(cellText=cell_text, rowLabels=rows, colLabels=cols, loc='center', cellLoc='center')
            table.scale(1, 2)
            table.set_fontsize(14)
            ax_tab.set_title('Dataset Counts', pad=20)

    plt.savefig(save_path, bbox_inches='tight')
    print(f"Overview saved to {save_path}")

if __name__ == "__main__":
    dataset = ECGCMRDataset(setting=TrainSetting.VALID)
    sample = dataset[0]
    plot_dataset_overview(ECGCMRDataset, sample, save_path="ecg_cmr_overview.png", task_name=dataset.task, task_type="Regression" if "regression" in dataset.task.lower() else "Binary")
