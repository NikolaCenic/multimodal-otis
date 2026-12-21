# MultiModal CLIP for ECG and Medical Imaging

This project implements a CLIP-based contrastive learning framework between ECG signals and other medical imaging modalities (Angiography, Echo, CMR, Chest X-ray).

## Structure

- `datasets.py`: Contains `MultiModalDataset` which generates dummy data for pretraining.
- `models.py`: Contains encoders for different modalities and the `CLIPModel` wrapper.
- `train.py`: The pretraining script using Hydra, AdamW, and Cosine Annealing.
- `configs/`: Hydra configuration files.

## Usage

To run pretraining with default settings (Angiography):
```bash
python train.py
```

To switch modalities:
```bash
python train.py modality=echo
python train.py modality=cmr
python train.py modality=cxr   # MIMIC ECG <-> chest X-ray, RAD-DINO encoder; see datasets/ECG_CXR.md
```

To override other parameters:
```bash
python train.py train.batch_size=16 train.lr=5e-5 model.embedding_dim=256
```

## Requirements

- torch
- torchvision
- hydra-core
- omegaconf
