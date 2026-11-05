import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import numpy as np   

import pandas as pd
import torch
import wfdb
import random
from tqdm import tqdm

import sys
sys.path.append("/home/nikolac/stenosis-classification")

from stenosis_classification.static_classification.mil_datasets import MILDataset
from stenosis_classification.static_classification.image_datasets import Transform
from stenosis_classification.static_classification.constants import (
    MAJOR_SEGMENTS,
    ARTERY_SEGMENTS,
)
import torch.nn.functional as F
from omegaconf import OmegaConf
import os
import omegaconf
from ast import literal_eval
from multimodal_clip.datasets.augmentations import ECGTransforms
from multimodal_clip.datasets.utils import TrainSetting
import json
import numpy as np

DATA_FILES = {
    TrainSetting.TRAIN:  lambda fold: f"/home/nikolac/stenosis-classification/stenosis_classification/data_scripts/Matched Data/data_resplits/train_fold_{fold}.csv",
   TrainSetting.VALID: lambda fold: f"/home/nikolac/stenosis-classification/stenosis_classification/data_scripts/Matched Data/data_resplits/val_fold_{fold}.csv",
    TrainSetting.TEST: lambda fold:"/home/nikolac/stenosis-classification/stenosis_classification/data_scripts/Matched Data/data_resplits/test.csv",
}
ECG_ANGIO_MATCH = "/home/nikolac/stenosis-classification/stenosis_classification/data_scripts/Matched Data/ecg_angio_match.csv"

BEST_SEGMENT_MIL = '09_13_07:27:47-ytok-segment_mil-vit-patch--1e-05-518-proximal--FINAL_RUNS-0.4_0.4_0.2'
PRECOMPUTED_PATCH_EMBEDDINGS_DIR ="/home/nikolac/stenosis-classification/stenosis_classification/clip/precomputed_embeddings/patch_embeddings"
class ECGAngioDataset(Dataset):
    '''
    Always uses precomputed patch embeddings based on the best SegmentMIL model
    '''
    
    def __init__(
        self,
        setting,
        ecg_augmentation=None,
        num_samples=-1,
        drop_views=False,
        segments=MAJOR_SEGMENTS,
        severity=70,
        resolution=518,
        fold=0
    ):
        super().__init__()
        self.ecg_length_seconds = 10
        self.precomputed_angio_embeddings = BEST_SEGMENT_MIL
        self.ecg_patch_size = [1, 24]
        self.num_samples = num_samples
        self.setting = setting
        self.segments = segments
        self.severity = severity
        self.fold = fold
        self.multiframe = OmegaConf.create(
                {
                    "frames_per_view": 1,
                    "left": 0,
                    "right": 0,
                    "spacing_left": 0,
                    "spacing_right": 0,
                }
            )
        self.angio_image_transform = Transform(
            backbone_type="vit",
            setting=setting,
            resolution=resolution,
            augmentation=False,
            frames_per_view=1,
            adjust_resolution=False,
        )
        if isinstance(drop_views, omegaconf.listconfig.ListConfig):
            drop_views = tuple(drop_views)
        self.drop_views = drop_views
        self.ecg_transform = ECGTransforms(
            augmentation=ecg_augmentation, setting=setting
        )

        self.load_samples()
        self.print_summary()

    def print_summary(self):
        print(f"--- ECGAngioDataset Summary ---")
        print(f"Source: /home/nikolac/stenosis-classification/stenosis_classification/data_scripts/Matched Data/data_splits/")
        print(f"Setting: {self.setting}")
        print(f"Paired Modalities: ECG, Angio")
        print(f"Dataset Size: {len(self.samples)}")
        labels = [s['target'][0] for s in self.samples]
        dist = {k: labels.count(k) for k in set(labels)}
        print(f"Binary Distribution (Patient-Level): {dist}")
        print(f"-------------------------------")

    def get_patient_level_labels(self, annotation):
        segment_labels = [annotation[s] for s in self.segments]
        rca_label = max(
            [annotation[s] for s in ARTERY_SEGMENTS["RCA"] if s in self.segments]
        )
        lca_label = max(
            [annotation[s] for s in ARTERY_SEGMENTS["LCA"] if s in self.segments]
        )
        patient_label = max(segment_labels)

        return [
            s >= self.severity
            for s in [patient_label, rca_label, lca_label, *segment_labels]
        ]

    def load_samples(self):
        data = pd.read_csv(DATA_FILES[self.setting](self.fold))
        #data["shape"] = data["shape"].apply(literal_eval)
        
        ecg_angio_match = pd.read_csv(ECG_ANGIO_MATCH)
        data = data.merge(ecg_angio_match, on="angio_key")
        self.samples = []
        
        with open(
                os.path.join(
                    PRECOMPUTED_PATCH_EMBEDDINGS_DIR,
                    self.precomputed_angio_embeddings,
                    "shapes.json",
                ),
                "r",
            ) as f:
                shapes = json.load(f)
                
        for (angio_key, ecg_file), angio_data in tqdm(
            data.groupby(["angio_key", "ecg_file"]), desc=f"Loading {self.setting} data"
        ):

            stenosis_targets = self.get_patient_level_labels(
                {
                    annot["ID_SEGMENT"]: annot["STENOSIS_DEGREE"]
                    for annot in literal_eval(angio_data.iloc[0]["annotation"])
                }
            )

            sample = {
                "angio_key": angio_key,
                "ecg_file": ecg_file,
                "target": stenosis_targets,
            }
            precomputed_embeddings_dir = os.path.join(PRECOMPUTED_PATCH_EMBEDDINGS_DIR,
                                self.precomputed_angio_embeddings
            )
            sample["precomputed_angio_embeddings"] = []
            sample["shape"] = shapes[angio_key]
            for k in os.listdir(precomputed_embeddings_dir):
                    embedding_file = os.path.join(
                        precomputed_embeddings_dir,
                        k,
                        f"{angio_key}.dat",
                    )
                    if os.path.isfile(embedding_file):
                        sample["precomputed_angio_embeddings"].append(embedding_file)

    
            self.samples.append(sample)

        print(f"Angio-ecg matches {self.setting} set: {len(self.samples)}")

    def load_ecg(self, sample):
        ecg, metadata = wfdb.rdsamp(sample["ecg_file"])
        ecg = torch.tensor(ecg).T.float()
        return self.ecg_transform(ecg, metadata["fs"], self.ecg_length_seconds)

    def load_angio(self, sample):
        if self.precomputed_angio_embeddings:
            transformation_cnt = random.randint(
                0, len(sample["precomputed_angio_embeddings"]) - 1
            )
            angio = torch.tensor(
                np.memmap(
                    sample["precomputed_angio_embeddings"][transformation_cnt],
                    dtype="float32",
                    mode="r",
                    shape=tuple(sample["shape"]),
                )
            )
            angulations = None

        else:
            angio = torch.stack(
                [
                    MILDataset.load_view_data(
                        v, self.angio_image_transform, self.multiframe
                    )
                    for v in sample["angio_views"]
                ]
            )
            angulations = torch.stack(
                [torch.tensor(v["angulation"]) for v in sample["angio_views"]]
            )

        if (
            self.drop_views
            and self.setting == "train"
        ):
            num_views = len(angio)
            if isinstance(self.drop_views, tuple) :
                k = int(num_views * (1 - random.uniform(*self.drop_views)))

            else:
                k = int(num_views * (1 - self.drop_views))
            k = max(1, k)
            views_to_keep = random.sample(list(range(num_views)), k)
            
            angio = angio[views_to_keep]
            if angulations is not None:
                angulations = angulations[views_to_keep]

        return angio, angulations

    def __len__(self):
        return self.num_samples if self.num_samples != -1 else len(self.samples)

    def __getitem__(self, ind):
        sample = self.samples[ind]
        ecg = self.load_ecg(sample)
        angio, angulations = self.load_angio(sample)
        return  {'ecg':ecg,
            'patch_size': self.ecg_patch_size,
            'angio':angio,
            'angulations':angulations,
            'angio_key':sample["angio_key"],
            'target':sample["target"]}

    @staticmethod
    def pad_data_(x: torch.tensor, max_views):
        # x is either K, FPV, 3, H,W or 11, DIM (if precomputed embeddings)
        if x is None:
            return torch.empty(0, dtype=torch.float32)

        if x.shape[0] == max_views:
            # this is the case when the angio features are precomputed
            return x
        else:
            pad = torch.zeros((max_views - x.shape[0], *x.shape[1:]))
            return torch.cat([x, pad], axis=0)

    @staticmethod
    def collate_fn_(batch):
        ecg_data = torch.stack([s['ecg'] for s in batch]).float()

        # ecg pos embeddings
        ecg_patch_size = batch[0]['patch_size']
        grid_width = batch[0]['ecg'].shape[-1] // ecg_patch_size[-1]
        grid_height = batch[0]['ecg'].shape[-2] // ecg_patch_size[-2]
        pos_embed_y = (
            torch.arange(grid_height).view(-1, 1).repeat(len(batch), 1, grid_width)
            + 1
        )
        # angio data
        angio_keys = [s['angio_key'] for s in batch]
        stenosis_targets = torch.tensor([s['target'] for s in batch]).float()

        num_views_per_patient = [s['angio'].shape[0] for s in batch]
        angio_data = torch.stack(
            [ECGAngioDataset.pad_data_(s['angio'], max(num_views_per_patient)) for s in batch]
        ).float()

        angulations = torch.stack(
            [ECGAngioDataset.pad_data_(s['angulations'], max(num_views_per_patient)) for s in batch]
        ).float()

        return {
            'ecg':ecg_data,
            'pos_embed_y':torch.LongTensor(pos_embed_y),
            'angio':angio_data,
            'num_views':num_views_per_patient,
            'angulations':angulations,
            'angio_keys':angio_keys,
            'stenosis_targets':stenosis_targets,
        }
def plot_dataset_overview(dataset_cls, sample, save_path="ecg_angio_overview.png", task_name="Stenosis Classification", task_type="Binary"):
            # sample['ecg']: [12, 5000]
            # sample['angio']: [num_views, 1, num_patches, embed_dim]
            ecg_data = sample['ecg']
            angio_features = sample['angio']
            num_views = angio_features.shape[0]
            
            fig = plt.figure(figsize=(24, 55))
            fig.suptitle(f"Task: {task_name} ({task_type})", fontsize=32, y=0.98)
            
            gs_main = fig.add_gridspec(3, 1, height_ratios=[1, 2, 1], hspace=0.3)
            
            # Top: 12 rows for ECG
            gs_ecg = gs_main[0].subgridspec(12, 1, hspace=0)
            ecg_np = ecg_data.numpy() if hasattr(ecg_data, 'numpy') else ecg_data
            for lead in range(12):
                ax = fig.add_subplot(gs_ecg[lead, 0])
                ax.plot(ecg_np[lead], linewidth=2.0)
                ax.set_ylabel(f"L{lead+1}")
                ax.set_yticks([-2.5, 0, 2.5, 5])
                ax.margins(x=0)
                if lead < 11:
                    ax.set_xticks([])
            
            # Middle: Grid for images
            cols = 4
            rows = int(np.ceil(num_views / cols))
            gs_img = gs_main[1].subgridspec(rows, cols, hspace=0.05, wspace=0.05)
            
            for i in range(num_views):
                r = i // cols
                c = i % cols
                ax = fig.add_subplot(gs_img[r, c])
                
                tokens = angio_features[i, 0].numpy() if hasattr(angio_features, 'numpy') else angio_features[i, 0]
                if np.all(tokens == 0):
                    ax.axis('off')
                    continue
                
                pca = PCA(n_components=3)
                pca_features = pca.fit_transform(tokens)
                pca_features = (pca_features - pca_features.min()) / (pca_features.max() - pca_features.min())
                
                grid_size = int(np.sqrt(tokens.shape[0]))
                image = pca_features.reshape(grid_size, grid_size, 3)
                
                ax.imshow(image)
                ax.axis('off')
                
            # Bottom: Distribution and Table
            settings = ["train", "val", "test"]
            dist_data = {}
            for s in settings:
                try:
                    ds = dataset_cls(setting=s, num_samples=-1)
                    labels = [samp['target'][0] for samp in ds.samples]
                    dist_data[s] = {k: labels.count(k) for k in set(labels)}
                except Exception as e:
                    print(f"Warning: Could not load {s} set: {e}")
                    
            gs_dist = gs_main[2].subgridspec(1, 2, width_ratios=[1.5, 1], wspace=0.3)
            ax_bar = fig.add_subplot(gs_dist[0])
            ax_tab = fig.add_subplot(gs_dist[1])
            
            if dist_data:
                classes = sorted(list(dist_data.get(settings[0], {}).keys()))
                if not classes:
                    classes = sorted(list(dist_data[list(dist_data.keys())[0]].keys()))
                x = np.arange(len(settings))
                width = 0.8 / max(1, len(classes))
                
                for i, cls in enumerate(classes):
                    counts = [dist_data.get(s, {}).get(cls, 0) for s in settings]
                    offset = (i - len(classes)/2 + 0.5) * width
                    ax_bar.bar(x + offset, counts, width, label=f'Stenosis >= 70%: {cls}')

                ax_bar.set_ylabel('Counts')
                ax_bar.set_title('Dataset Distribution')
                ax_bar.set_xticks(x)
                ax_bar.set_xticklabels([s.capitalize() for s in settings])
                ax_bar.legend()

                cell_text = []
                for s in settings:
                    row = [dist_data.get(s, {}).get(cls, 0) for cls in classes]
                    row.append(sum(row))
                    cell_text.append(row)
                
                cols_labels = [f'{cls}' for cls in classes] + ['Total']
                rows_labels = [s.capitalize() for s in settings]
                
                ax_tab.axis('off')
                table = ax_tab.table(cellText=cell_text, rowLabels=rows_labels, colLabels=cols_labels, loc='center', cellLoc='center')
                table.scale(1, 2)
                table.set_fontsize(14)
                ax_tab.set_title('Dataset Counts', pad=20)

            plt.savefig(save_path, bbox_inches='tight')
            print(f"Overview saved to {save_path}")
            
if __name__ == "__main__":
        dataset = ECGAngioDataset(setting="val", num_samples=10)
        sample = dataset[0]
        plot_dataset_overview(ECGAngioDataset, sample, save_path="ecg_angio_overview.png", task_name="Stenosis Classification", task_type="Binary")        