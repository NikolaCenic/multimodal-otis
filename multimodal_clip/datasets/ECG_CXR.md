# ECG ↔ Chest X-ray (MIMIC) contrastive learning

## Steps

1. **Collect pairs**: `python -m multimodal_clip.datasets.prepare_ecg_cxr_data`
   writes `/opt/data/mimic/ecg-cxr/splits/{all,train,val,test}.csv` + `summary.md`
   (already run, see numbers below).
2. **Get the images**: MIMIC-CXR-JPG is unzipped at `/opt/data/mimic-cxr/files/pXX/pSUBJECT/sSTUDY/<dicom_id>.jpg`
   (all 377,110 images).
3. **Precompute CXR embeddings** for all 377,110 MIMIC-CXR images (all views):
   `CUDA_VISIBLE_DEVICES=0 python /opt/data/mimic-cxr/extract_cxr_embeddings.py`
   (standalone, outside this repo) writes `/opt/data/mimic-cxr/embeddings/rad-dino/`: `features_cls.npy` (N×768 float16),
   `done.npy` (N bool), `index.csv` (row ↔ dicom_id, subject, study, view, path), and `meta.json`.
   The store doesn't depend on the splits, and the extraction is resumable (only rows with `done=False` are encoded on a rerun).
   The dataset gathers the rows of its samples into one in-memory tensor at startup. Studies without an embedding are dropped.
4. **Train**: `python train.py modality=cxr`
   (or `wandb sweep task_sweeps/cxr_sweep.yaml` for the lr grid).
   The CXR side is always the frozen precomputed features; RAD-DINO itself is never run or fine-tuned during training.

## CXR encoder: Microsoft RAD-DINO (`microsoft/rad-dino`)

- DINOv2 ViT-B/14 (86.6M params), trained self-supervised, image-only, on ~880k chest X-rays
  (MIMIC-CXR, CheXpert, NIH-CXR14, PadChest, BRAX). It is the image encoder of MAIRA-2.
  Frozen, it matches or beats text-supervised CXR encoders (BiomedCLIP, CheXzero) on
  classification and segmentation probes.
- Why this one: an image-only SSL encoder doesn't bake in report-text semantics, which suits
  pairing with ECG. It loads in one line through HF `transformers` (no extra dependency), and its
  768-d CLS token makes a compact frozen feature.
- Input: 518×518, grayscale replicated to RGB, shortest-edge bicubic resize + center crop,
  normalized with mean 0.5307 / std 0.2583. The embedding is `pooler_output`, the CLS token after the final layernorm.
- `models/cxr.py::CXREncoder` = `Linear(768, embedding_dim)` on the precomputed CLS features `(B,768)`;
  it has no backbone. The extraction uses the single deterministic view (no image augmentation).
- Caveat: RAD-DINO saw MIMIC-CXR images (no labels) during its pretraining. That's fine for ECG-CXR
  pretraining, but keep it in mind if you report CXR-side results on MIMIC.

## How ECG and CXR are matched

| Source | Table | Time |
|---|---|---|
| ECG | MIMIC-IV-ECG `record_list.csv`, tensors `/opt/data/mimic/ecg/processed/p{subject}_s{study}.pt` | `ecg_time` |
| CXR | MIMIC-CXR `mimic-cxr-2.0.0-metadata.csv.gz` | `StudyDate` + `StudyTime` |

1. **CXR view filter**: frontal only (PA/AP). One image per CXR study: PA preferred over AP, then the largest image.
2. **Same patient, same time frame**: MIMIC-IV-ECG and MIMIC-CXR share the MIMIC-IV per-patient date
   shift, so timestamps are directly comparable (check: 39k CXR studies have an ECG within 1h, a peak that
   wouldn't exist with misaligned shifts). A pair is an (ECG, CXR study) of the same `subject_id` with
   **|ecg_time − cxr_time| ≤ 24h**, the same window used for the ECG-lab-test pairs.
   All pairs in the window are stored with `time_diff_hours`, `ecg_minus_cxr_hours` and `ecg_rank_for_cxr`.
3. **Sampling unit = one CXR study.** Training draws a random ECG among those matched to the study
   (natural augmentation, and no duplicate image inside a batch, which would create false negatives
   for InfoNCE). Val/test always use the ECG closest in time. `modality.max_time_diff_hours`
   narrows the window at load time (e.g. 6h) without re-running the prep.
4. **Labels**: CheXpert labels (`mimic-cxr-2.0.0-chexpert.csv.gz`) are attached per CXR study.
5. **Splits**: patient-level, from the shared held-out lists `/opt/data/mimic/subject_splits/{val,test}_subjects.csv`
   (the val/test subjects of the ECG-lab-test splits, created by `datasets/subject_splits.py`). Subjects in
   those lists go to val/test, all others to train, so a CLIP-pretrained ECG encoder never sees
   lab-test val/test patients.

Result (24h window):

| split | pairs | ECGs | CXR studies (samples) | subjects |
|---|---|---|---|---|
| train | 128,625 | 104,564 | 83,198 | 36,812 |
| val | 21,170 | 16,540 | 12,971 | 4,088 |
| test | 21,530 | 16,632 | 13,241 | 4,046 |

Median |ECG−CXR| = 3.5h. Closest ECG within 1h / 6h / 24h: 39k / 84k / 109k studies.

## Online evaluation (ECG linear probe)

Each epoch, `ECGCXRLabelsDataset` (closest ECG per CXR study, ECG only) trains a fresh linear probe on
the frozen ECG embedding to predict the paired CXR's CheXpert findings with a direct ECG correlate, the
heart-failure group: **Cardiomegaly, Pleural Effusion, Edema** (val prevalence 22.1% / 23.6% / 15.9%).
Positive → 1, negative/not mentioned → 0, uncertain → masked out of the loss and the metric. The macro ROC-AUC
over the three (`Online Eval/Valid_ROC-AUC`) is used to pick the best checkpoint, as in the other modalities.
Per-finding AUCs are logged too: `Online Eval/Valid_ROC-AUC/<finding>` per probe epoch, and
`Online Eval/Epoch_Best_ROC-AUC/<finding>` per outer epoch (from the probe epoch with the best macro AUC).
