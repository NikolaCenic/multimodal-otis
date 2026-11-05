from stence.stenosis_classification.static_classification.datasets_utils import read_data
from stence.stenosis_classification.static_classification.image_datasets import (
    BaseDataset,
    Transform,
)

from stence.stenosis_classification.static_classification.standard_angulations_utils import StandardCoronaryView, create_standard_angulations_circles, assign_standard_angulations
import pandas as pd
import torch
import numpy as np
import random
import os
import math
from enum import Enum
from collections import Counter
import json
from sklearn.cluster import KMeans
from scipy.stats import norm
from PIL import Image
import nibabel as nib
from typing import List
from ast import literal_eval
from torch.utils.data import Dataset
import cv2
from stence.stenosis_classification.static_classification.constants import ARTERY_SEGMENTS
from omegaconf import OmegaConf

class KeyFrameStrategy(Enum):
    SEGMENTATION = "segmentation"
    DOCTORS = "doctors"
    MIDDLE = "middle"
    RANDOM = "random"
class MILDataset(BaseDataset):
    def __init__(
        self,
        backbone_type: str,
        setting: str,
        resolution: int,
        severity: int,
        segment_based: bool,
        artery_based: bool,
        segments: List[int],
        multiframe: OmegaConf,
        augmentation: str = "base",
        data_file=None,
        key_frame_strategy:KeyFrameStrategy=KeyFrameStrategy.SEGMENTATION,
        remove_repeating_angulations=False,
        resize_lower_resolution=True,
        variable_views=False,
        views_range = (0, math.inf),
        percentage_of_stenosis_free_views_to_drop: float = 0,
        standard_angulation_to_drop:List[StandardCoronaryView]=[],
        
    ):
        self.percentage_of_stenosis_free_views_to_drop = percentage_of_stenosis_free_views_to_drop
        self.standard_angulation_to_drop = standard_angulation_to_drop
        self.gold_standard_annotations = None
        self.segment_based = segment_based
        self.artery_based = artery_based
        self.key_frame_strategy = key_frame_strategy
        self.first_frame = lambda x: max(x - 10, 0)
        self.multiframe = multiframe
        self.variable_views = variable_views
        self.remove_repeating_angulations = remove_repeating_angulations
        self.views_range = views_range
        if remove_repeating_angulations:
            print(f"REMOVING REPEATING ANGULATIONS!")
        assert (
            self.multiframe.frames_per_view
            == 1 + self.multiframe.left + self.multiframe.right
        )
        super().__init__(
            backbone_type=backbone_type,
            setting=setting,
            resolution=resolution,
            only_key_frames=False,
            severity=severity,
            frames_per_view=multiframe.frames_per_view,
            segments=segments,
            augmentation=augmentation,
            data_file=data_file,
            resize_lower_resolution=resize_lower_resolution,
        )
        samples_per_patient = [len(i["views_and_key_frames"]) for i in self.samples]
        self.max_samples = max(samples_per_patient)
        self.min_samples = min(samples_per_patient)
        print(f"Views per patient: {self.min_samples} - {self.max_samples}")
        print(f"Using {key_frame_strategy.value} key frame strategy!")
        sorted_items = sorted(Counter(samples_per_patient).items(), key=lambda x: x[0])


        print(sorted_items)

    def get_key_frame(self, key_frame, doctors_key_frame,total_frames):
        if self.key_frame_strategy == KeyFrameStrategy.SEGMENTATION:
            return key_frame
        elif self.key_frame_strategy == KeyFrameStrategy.MIDDLE:
            return int(total_frames//2)
        elif self.key_frame_strategy == KeyFrameStrategy.RANDOM:
            return int(random.randint(0, total_frames-1))
        elif self.key_frame_strategy == KeyFrameStrategy.DOCTORS:
            return  int(total_frames//2 if  math.isnan(doctors_key_frame) else doctors_key_frame) 
        
    def get_data_file(self):
        if self.variable_views: # only for test set (tmi review request)
            assert self.setting == 'test'
            return f"../data_scripts/Matched Data/data_splits/real_world_test_set.csv"
        elif self.setting == 'gold_standard':
            return "../data_scripts/Matched Data/data_splits/gold_standard.csv"
            
        else:
            
            return f"../data_scripts/Matched Data/data_splits/old_{self.setting}.csv"

    def get_class_weights(self):
        print("Getting label weights..")
        bin_count = torch.stack([torch.tensor(s["label"]) for s in self.samples]).sum(0)

        pos_counts = bin_count
        neg_counts = len(self.samples) - bin_count
        if self.artery_based or self.segment_based:
            assert all(pos_counts + neg_counts == len(self.samples))
        else:
            assert pos_counts + neg_counts == len(self.samples)
        total = pos_counts + neg_counts + 1
        weight_pos = total / (pos_counts + 1)
        weight_neg = total / (neg_counts + 1)
        return weight_pos, weight_neg

    def _get_segment_annotations_for_patient_(self, df):
        assert (
            len(
                df["annotation"]
                .apply(lambda x: tuple([v["STENOSIS_DEGREE"] for v in x]))
                .unique()
            )
            == 1
        )
        return {
            sa["ID_SEGMENT"]: sa["STENOSIS_DEGREE"] for sa in df["annotation"].iloc[0]
        }

    def _get_patient_label_(self, df: pd.DataFrame):

        stenosis_in_segments = self._get_segment_annotations_for_patient_(df)
        assert len(stenosis_in_segments) == 16 and sorted(
            list(stenosis_in_segments.keys())
        ) == list(range(1, 17))

        major_segment_max_stenosis = max(
            [v for k, v in stenosis_in_segments.items() if k in self.segments]
        )

        minor_segment_max_stenosis = max(
            [v for k, v in stenosis_in_segments.items() if k not in self.segments],
            default=0,
        )
        # keep only major segments
        if major_segment_max_stenosis < self.severity < minor_segment_max_stenosis:
            return None, None
            # raise Exception('This Should be handelled when creating the sets!')

        cls_label = major_segment_max_stenosis >= self.severity

        artery_labels = self.get_artery_labels(stenosis_in_segments)
        segments_labels = [
            stenosis_in_segments[i] >= self.severity for i in self.segments
        ]
        stenosis_percentage = [stenosis_in_segments[i] for i in self.segments]
        if self.artery_based and self.segment_based:
            return [cls_label, *artery_labels, *segments_labels], stenosis_percentage
        elif self.artery_based:
            return [cls_label, *artery_labels], stenosis_percentage
        elif self.segment_based:
            return [cls_label, *segments_labels], stenosis_percentage

        else:
            return cls_label, stenosis_percentage

    def get_artery_labels(self, stenosis_in_segments):
        arterty_labels = []
        for artery, artery_segments in ARTERY_SEGMENTS.items():
            arterty_labels.append(
                any(
                    [
                        stenosis_in_segments[s] >= self.severity
                        for s in self.segments
                        if s in artery_segments
                    ]
                )
            )
        return arterty_labels

    def filter_siud_views(self, siud_data):
        '''def get_stenosis_free_views(siud_data):
            views_without_stenosis = []
            for view, view_data in siud_data.groupby("view"):
                stenosis_free_view = True
                for _, row in view_data.iterrows():
                    if (
                        row["segment"] in self.segments
                        and np.array(row["severity"]).mean() >= self.severity
                    ):
                        stenosis_free_view = False
                        break
                if stenosis_free_view:
                    views_without_stenosis.append(view)
            return views_without_stenosis

        

        def remove_stenosis_free_samples(siud_data):
            stenosis_free_views = get_stenosis_free_views(siud_data)
            cnt_stenosis_free_views_to_remove = int(
                len(stenosis_free_views)
                * self.percentage_of_stenosis_free_views_to_drop
            )
            if cnt_stenosis_free_views_to_remove == 0:
                return siud_data
            stenosis_free_views_to_remove = random.sample(
                stenosis_free_views, cnt_stenosis_free_views_to_remove
            )
            return siud_data[~siud_data["view"].isin(stenosis_free_views_to_remove)]
        '''
        def remove_views_from_standard_angulations(siud_data):
            circles = create_standard_angulations_circles()
            siud_data['standard_angulation'] = siud_data['angulation'].apply(lambda angulation: assign_standard_angulations(circles, angulation[0], angulation[1]))
            for standard_angulation in self.standard_angulation_to_drop:
                pre_filter_total = len(siud_data)
                siud_data = siud_data[siud_data['standard_angulation'] != standard_angulation.label]
                if pre_filter_total != len(siud_data):
                    print(f'{len(siud_data)}/{pre_filter_total}')
            return siud_data
        
        #siud_data = siud_data[siud_data["segment"].isin([-1, *self.segments])]
        assert not (
            self.percentage_of_stenosis_free_views_to_drop > 0
            and self.standard_angulation_to_drop
        )
        #siud_data = remove_stenosis_free_samples(siud_data)
        if self.standard_angulation_to_drop:
            siud_data = remove_views_from_standard_angulations(siud_data)
        return siud_data
    @staticmethod
    def get_angulation(df_row):
   
        metadata_json = df_row["metadata_path"]
        with open(metadata_json, "r") as f:
                dicom_meta = json.load(f)
        primary_angle = literal_eval(dicom_meta.get("Positioner Primary Angle", "None"))
        secondary_angle = literal_eval(
            dicom_meta.get("Positioner Secondary Angle", "None")
        )
        if primary_angle is not None and secondary_angle is not None:
            return primary_angle, secondary_angle
        else:
            return "not_present"
    def get_doctors_key_frame(self, df_row):
        metadata_json = df_row["metadata_path"]
        with open(metadata_json, "r") as f:
            dicom_meta = json.load(f)
        if 'Representative Frame Number' in dicom_meta:
            doctors_key_frame = literal_eval(dicom_meta.get('Representative Frame Number'))
            if math.isnan(doctors_key_frame):
                return math.nan
            else:
                return doctors_key_frame - 1
        return  math.nan
            

    def get_view_data(self, df_row):
        return {
            "mmap_path": df_row["mmap_path"],
            # "nifti":df_row["mmap_path"].replace('MMAPS_XA_Files','FILTERED_NIFTI_XA_Files').replace('.dat', '.nii.gz'),
            "key_frame": self.get_key_frame(df_row["key_frame"],
                                            doctors_key_frame = df_row["doctors_key_frame"], 
                                            total_frames=df_row["shape"][0]),
            "shape": df_row["shape"],
            "angulation": df_row["angulation"],
        }
    def format_siud_data(self, siud_data):
        return siud_data
    
    def load_samples(self):
        print(f"Loading data from {self.data_file}")
        data = read_data(self.data_file)[0]
        print(data.columns)

        data["angulation"] = data.apply(lambda x: self.get_angulation(x), axis=1)
        total_views = len(data)
        data = data[data["angulation"] != "not_present"]
        print(f"{len(data)}/{total_views} have angulation information!")
        data["doctors_key_frame"] = data.apply(lambda x: self.get_doctors_key_frame(x), axis=1)
        print(f'{data["doctors_key_frame"].notna().sum()}/{len(data)} views have doctors key frames!')

        self.samples = []
        print(len(data['siud'].unique()))
        for siud, siud_data in data.groupby("siud"):
            # remove repeating angulation
            if self.remove_repeating_angulations:
                siud_data = siud_data.drop_duplicates(subset="angulation", keep="first")
            # sort based on angulations
            siud_data = siud_data.loc[siud_data["angulation"].sort_values().index]

            # get label
            label, stenosis_percentage = self._get_patient_label_(siud_data)
            
            # format siud data
            siud_data = self.format_siud_data(siud_data)
            # filter out views - used only on gold_standard dataset (see )
            siud_data = self.filter_siud_views(siud_data)
            
            if len(siud_data) == 0:
                print(f'{siud} sample removed because all its data was filtered!')
                continue  # no siud data (happens when we filter out stenosis free samples for negative samples)
            if label is None:
                print(f'{siud} sample removed because of minor > thr > major!')
                continue  # skipping since stenosis in minor > thr > major
            
            assert len(siud_data) == len(
                siud_data["view"].unique()
            ), f'{len(siud_data)} {len(siud_data["view"].unique())}'
            if self.views_range[0] <= len(siud_data["view"].unique()) <= self.views_range[1]:
                self.samples.append(
                    {
                        "siud": siud,
                        "label": label,
                        "stenosis_percentage": stenosis_percentage,
                        "views_and_key_frames": [
                            self.get_view_data(row) for _, row in siud_data.iterrows()
                        ],
                    }
                )

    @staticmethod
    def select_frames_to_use(key_frame, max_frame, min_frame, multiframe):
        if multiframe.frames_per_view == 1:
            return [key_frame]
        else:
            left_frames = np.linspace(
                max(min_frame, key_frame - multiframe.spacing_left),
                key_frame,
                multiframe.left + 1,
            )[:-1]
            left_frames = np.round(left_frames).astype(np.int32)

            right_frames = np.linspace(
                key_frame,
                min(max_frame, key_frame + multiframe.spacing_right),
                multiframe.right + 1,
            )[1:]
            right_frames = np.round(right_frames).astype(np.int32)
            selected_frames = [*left_frames, key_frame, *right_frames]
            return selected_frames

    @staticmethod
    def load_view_data(x, image_transform, multiframe):
        frames_to_use = MILDataset.select_frames_to_use(
            x["key_frame"],
            max_frame=x["shape"][0] - 1,
            min_frame=0,
            multiframe=multiframe,
        )
        data = np.memmap(
            x["mmap_path"], dtype="float32", mode="r", shape=tuple(x["shape"])
        )[frames_to_use]
        return image_transform(data)

    def create_angulation_bins(self, n_bins):
        def sort_centroids(centroids):
            # Sort by x (left to right), then y (bottom to top)
            idx = np.lexsort((centroids[:, 1], centroids[:, 0]))  # secondary, primary
            return centroids[idx]

        if n_bins < 1:
            return None
        angulations = np.array(
            [v["angulation"] for s in self.samples for v in s["views_and_key_frames"]]
        )
        # KMeans clustering
        kmeans = KMeans(n_clusters=n_bins, random_state=42)
        kmeans.fit_predict(angulations)
        # spatial sorting
        sorted_cluster_centroids = sort_centroids(kmeans.cluster_centers_)

        return torch.tensor(sorted_cluster_centroids).float()

    def __getitem__(self, ind):

        sample = self.samples[ind]
        views_and_key_frames = sample["views_and_key_frames"]
        images = torch.stack(
            [
                self.load_view_data(v, self.image_transformer, self.multiframe)
                for v in views_and_key_frames
            ]
        )
        angulations = torch.stack(
            [
                torch.as_tensor(v["angulation"], dtype=torch.float32)
                for v in views_and_key_frames
            ]
        )
        number_of_views = len(views_and_key_frames)
        if number_of_views < self.max_samples:
            padding_samples = self.max_samples - number_of_views

            images = torch.concat(
                [
                    images,
                    torch.zeros((padding_samples, *images[0].shape)),
                ]
            )
            angulations = torch.concat(
                [angulations, torch.zeros((padding_samples, *angulations[0].shape))]
            )

        label = torch.tensor(sample["label"], dtype=torch.float32)
        stenosis_percentage = torch.tensor(
            sample["stenosis_percentage"], dtype=torch.float32
        )
        return (
            images,
            label,
            number_of_views,
            sample["siud"],
            angulations,
            stenosis_percentage,
        )
        



class MILDatasetGoldStandard(MILDataset):
    def __init__(
        self,
        **kwargs,
    ):
        print(f"EVALUATING ON GOLD STANDARD ANNOTATIONS FROM THE DOCTORS!")
        
        self.load_metadata()
        super().__init__(**kwargs)

    def load_metadata(self):
        with open("../data_scripts/METADATA.json", "r") as f:
            self.metadata = json.load(f)
    def format_siud_data(self, siud_data):
        data = []
        for (siud, view), view_data in siud_data.groupby(["siud", "view"]):
            frame_paths = list(sorted(set(view_data["frame_path"]), key=lambda x: int(x.split('/')[-1].strip('.png'))))
            data.append(
                {
                    "siud": siud,
                    "view": view,
                    "angulation": view_data.iloc[0]["angulation"],
                    "key_frame": min(5, len(frame_paths)-1),
                    "frame_paths":frame_paths,
                    "doctors_key_frame":view_data.iloc[0]["doctors_key_frame"]
                }
            )
        return pd.DataFrame(data)

    

    def get_data_file(self):
        return "../data_scripts/gold_standard_test_set/test_data.csv"

    def _get_segment_annotations_for_patient_(self, siud_data):
        segment_annotations_for_patient = {i: 0 for i in range(1, 17)}
        for _, row in siud_data.iterrows():
            segment = row["segment"]
            if segment == -1:
                continue
            segment_severity = np.array(row["severity"]).mean()
            segment_annotations_for_patient[segment] = max(
                segment_annotations_for_patient[segment], segment_severity
            )
        return segment_annotations_for_patient

    def get_angulation(self, df_row):
        metadata = self.metadata[df_row["siud"]][df_row["view"]]["dicom_meta"]
        primary_angle = literal_eval(metadata["Positioner Primary Angle"])
        secondary_angle = literal_eval(metadata["Positioner Secondary Angle"])

        return primary_angle, secondary_angle

    def get_doctors_key_frame(self, df_row):
        return math.nan
    
    def get_view_data(self, df_row):
        return {
            "frame_paths": df_row["frame_paths"],
            "key_frame": self.get_key_frame(key_frame=df_row["key_frame"], 
                                            doctors_key_frame = df_row["doctors_key_frame"], 
                                            total_frames=len(df_row['frame_paths'])-1),
            "angulation": df_row["angulation"],
        }

    @staticmethod
    def load_view_data(x, image_transform, multiframe):
        frames_to_use = MILDataset.select_frames_to_use(
            x["key_frame"],
            max_frame=len(x["frame_paths"])-1,
            min_frame=0,
         
            multiframe=multiframe,
        )
        try:
            data = np.stack([np.array(Image.open(x["frame_paths"][i])) for i in frames_to_use])
        except Exception as e:
            raise Exception(e)
        return image_transform(data)


class CADICAMILDataset(MILDataset):
    def __init__(
        self,
        backbone_type,
        resolution,
        severity,
        multiframe,
        no_stenosis_severity=None,
    ):
        self.no_stenosis_severity = (
            no_stenosis_severity if no_stenosis_severity is not None else severity
        )
        super().__init__(
            backbone_type=backbone_type,
            setting="test",
            resolution=resolution,
            severity=severity,
            segment_based=False,
            artery_based=False,
            segments=None,
            multiframe=multiframe,
            augmentation=False,
        )

    def get_data_file(self):
        return f"../data_scripts/Matched Data/data_splits/test_set_cadica.csv"

    def load_view_data(self, x):
        frames_to_use = self.select_frames_to_use(
            x["key_frame"], max_frame=x["max_frame"], min_frame=x["min_frame"],multiframe=self.multiframe
        )
        view_frames = x["frames"]

        frames = []
        for f in frames_to_use:
            frame_path = view_frames[view_frames["frame_index"] == f][
                "frame_path"
            ].iloc[0]
            frames.append(np.array(Image.open(frame_path)))

        return self.image_transformer(np.stack(frames))

    def load_samples(self):
        set_data = pd.read_csv(self.data_file)
        set_data["severities"] = set_data["severities"].apply(literal_eval)
        self.samples = []
        for patient, patient_data in set_data.groupby("patient"):
            views_and_key_frames = []
            for view, view_data in patient_data.groupby("view"):
                key_row = view_data[
                    view_data["surviving_pixels"] == view_data["surviving_pixels"].max()
                ].iloc[0]
                views_and_key_frames.append(
                    {
                        "view": view,
                        "frames": view_data[["frame_path", "frame_index"]],
                        "severity": view_data["severities"]
                        .apply(lambda x: max(x, default=0))
                        .max(),
                        "key_frame": key_row["frame_index"],
                        "min_frame": view_data["frame_index"].min(),
                        "max_frame": view_data["frame_index"].max(),
                    }
                )

            no_stenosis_views = [
                x
                for x in views_and_key_frames
                if x["severity"] < self.no_stenosis_severity
            ]
            if no_stenosis_views == views_and_key_frames:
                self.samples.append(
                    {
                        "siud": patient,
                        "label": 0,
                        "views_and_key_frames": no_stenosis_views,
                    }
                )
            elif max([x["severity"] for x in views_and_key_frames]) >= self.severity:
                self.samples.append(
                    {
                        "siud": patient,
                        "label": 1,
                        "views_and_key_frames": views_and_key_frames,
                    }
                )

    def __getitem__(self, ind):
        sample = self.samples[ind]
        views_and_key_frames = sample["views_and_key_frames"]
        images = torch.stack([self.load_view_data(v) for v in views_and_key_frames])

        number_of_views = len(views_and_key_frames)
        if number_of_views < self.max_samples:
            padding_samples = self.max_samples - number_of_views
            images = torch.concat(
                [images, torch.zeros((padding_samples, *images[0].shape))]
            )

        label = torch.tensor(sample["label"], dtype=torch.float32)
        return (
            images,
            label,
            number_of_views,
            sample["siud"],
            torch.zeros((self.max_samples, 2)),
            torch.zeros(1),
        )


class SegmentationDataset(Dataset):
    def __init__(self, task, setting, backbone_type, resolution):
        assert task in ["stenosis", "syntax"]
        self.data_dir = f"/opt/data/arcade/{task}/{setting}"
        self.setting = setting
        self.image_transformer = Transform(
            backbone_type=backbone_type,
            setting=setting,
            resolution=resolution,
            frames_per_view=1,
            augmentation=False,
        )
        self.load_samples()

    def load_samples(self):
        with open(
            os.path.join(self.data_dir, "annotations", f"{self.setting}.json"), "r"
        ) as f:
            annotations = json.load(f)
        samples = {
            i["id"]: {
                "path": os.path.join(self.data_dir, "images", i["file_name"]),
                "segmentations": [],
                "shape": (i["height"], i["width"]),
            }
            for i in annotations["images"]
        }

        for annotation in annotations["annotations"]:
            samples[annotation["image_id"]]["segmentations"].extend(
                annotation["segmentation"]
            )
        samples = {k: v for k, v in samples.items() if k < 200}  # in [4,5,6,9,11,15]}
        samples = {k: samples[k] for k in sorted(samples.keys())}
        self.samples = list(samples.values())

        print(f"{self.__len__()} sample loaded from {self.data_dir}!")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, ind):
        sample = self.samples[ind]
        x = torch.tensor(np.array(Image.open(sample["path"])))
        if len(x.shape) == 3 and x.shape[-1] == 3:
            x = x[:,:,0]
        x = self.image_transformer(x).squeeze(0)
        # create mask
        mask = np.zeros(sample["shape"])
        # draw segmentations
        segmentations = [
            np.array(seg, dtype=np.int32).reshape(-1, 1, 2)
            for seg in sample["segmentations"]
        ]
        cv2.fillPoly(mask, segmentations, color=1)
        # resize
        mask = cv2.resize(mask, x.shape[-2:], interpolation=cv2.INTER_NEAREST)
        return x, torch.tensor(mask).float()


if __name__ == "__main__":
    from constants import MAJOR_SEGMENTS
    per_side = 0  # 7
    total = per_side * 2 + 1
    multiframe = OmegaConf.create(
        {
            "frames_per_view": total,
            "left": per_side,
            "right": per_side,
            "spacing_left": 2*per_side,
            "spacing_right": 2*per_side,
        }
    ) 
    
    d = MILDataset(
                backbone_type="vit",
                setting='test',
                resolution=518,
                severity=70,
                segment_based=True,
                artery_based=True,
                segments=[1, 2, 3, 5, 6, 7, 11, 13],
                multiframe=multiframe,
                key_frame_strategy=KeyFrameStrategy.SEGMENTATION,
                variable_views = True,
            )
    print(len(d.samples))
    print(sum([len(s['views_and_key_frames']) for s in d.samples ]))
    exit()

    d = MILDatasetGoldStandard(
            backbone_type="vit",
            setting='test',
            resolution=518,
            severity=70,
            segment_based=True,
            artery_based=True,
            segments=[1, 2, 3, 5, 6, 7, 11, 13],
            multiframe=multiframe,
            key_frame_strategy=KeyFrameStrategy.SEGMENTATION,
            variable_views = True,
            standard_angulation_to_drop = [StandardCoronaryView.RAO30_CRANIAL30]
        )
    exit()
    for sv in StandardCoronaryView:
        d = MILDataset(
                backbone_type="vit",
                setting='test',
                resolution=518,
                severity=70,
                segment_based=True,
                artery_based=True,
                segments=[1, 2, 3, 5, 6, 7, 11, 13],
                multiframe=multiframe,
                key_frame_strategy=KeyFrameStrategy.SEGMENTATION,
                variable_views = False,
                standard_angulation_to_drop = [sv]
            )
    print('000000000000000000000000000000000000000000000000000000000000000')
    '''
    
    d = MILDatasetGoldStandard(
            backbone_type="vit",
            setting='test',
            resolution=518,
            severity=70,
            segment_based=True,
            artery_based=True,
            segments=[1, 2, 3, 5, 6, 7, 11, 13],
            multiframe=multiframe,
            key_frame_strategy=KeyFrameStrategy.SEGMENTATION,
            variable_views = True,
            standard_angulation_to_drop = [StandardCoronaryView.RAO30_CRANIAL30]
        )
    '''