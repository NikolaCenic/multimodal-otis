# UK Biobank ECG and CMR (Imaging) Matched Data Summary

Based on an investigation of `/opt/data/ukbb/projects/ecgs`, we found paired Cardiac Magnetic Resonance (CMR) and Electrocardiogram (ECG) data. The matched data is identified by the `_ecg_imaging` suffix in the filenames. 

The data is split into train, validation (val), and test sets.

## Matched Datasets Overview

### 1. Training Set
- **ECG Signals**: `ecgs_train_ecg_imaging_noBase_gn.pt`
  - Type: `torch.Tensor`
  - Shape: `[28030, 12, 5000]` (28,030 samples, 12 leads, 5,000 timepoints)
  - Dtype: `torch.float32`
- **CMR Images**: `images_train_ecg_imaging.pt`
  - Type: `list` of `torch.Tensor`
  - Length: 28,030 samples
  - Content: Tensors containing CMR imaging data (e.g., shape `[3, 50, 50]` or similar depending on slicing). Dtype: `torch.float64`
- **IDs**: `train_ids_ecg_imaging.pt`
  - Type: `list` of patient IDs.

### 2. Validation Set
- **ECG Signals**: `ecgs_val_ecg_imaging_noBase_gn.pt`
- **CMR Images**: `images_val_ecg_imaging.pt`
- **IDs**: `val_ids_ecg_imaging.pt` (List length: ~6,253)

### 3. Test Set
- **ECG Signals**: `ecgs_test_ecg_imaging_noBase_gn.pt`
- **CMR Images**: `images_test_ecg_imaging.pt`
- **IDs**: `test_ids_ecg_imaging.pt` (List length: ~6,254)

## Labels Subdirectory (`labelsOneHot/`)
The labels for various downstream tasks are stored in the `/opt/data/ukbb/projects/ecgs/labelsOneHot` directory. 
- Format: `.pt` files containing one-hot encoded (or categorical/continuous) targets.
- Splits matching the datasets: `labels_train_<task>.pt`, `labels_val_<task>.pt`, `labels_test_<task>.pt` (and some `_balanced` variations).
- Available Tasks / Labels include:
  - Coronary Artery Disease (CAD): `CAD_all`, `CAD_future`, `CAD_past`
  - Body Mass Index (BMI): `BMI`
  - Diabetes: `diabetes_all`
  - Atrial Flutter/Fibrillation: `flutter_all`
  - Myocardial Infarction: `infarct_future`
  - Left Ventricular Mass (LVM) Regression: `LVM_regression_div300`
  - General Regression tasks: `Regression_normed`, `Regression_stdNormed`

## Key Findings
- The datasets provide a pre-processed, multimodal match of exactly paired ECG and CMR imaging data.
- The ECGs are standardized into `12x5000` arrays (12 leads, presumably 500Hz for 10 seconds).
- The imaging data consists of variable-sized 3D/4D tensors depending on the exact slice/frame extractions stored as lists of PyTorch tensors.
- Both data and labels can be natively loaded using `torch.load()`.
