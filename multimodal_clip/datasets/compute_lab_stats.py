import torch
from tqdm import tqdm
from multimodal_clip.datasets.ecg_labs import ECGLabsDataset, LAB_TESTS
from multimodal_clip.datasets.utils import TrainSetting

def main():
    dataset = ECGLabsDataset(TrainSetting.TRAIN)
    all_labs = []
    
    for sample in tqdm(dataset.samples):
        labs = torch.tensor([float(sample[lab_test]) for lab_test in LAB_TESTS], dtype=torch.float32)
        all_labs.append(labs)
    
    all_labs = torch.stack(all_labs)
    log_labs = torch.log1p(all_labs)
    
    means = []
    stds = []
    for j in range(all_labs.shape[1]):
        valid_vals = log_labs[:, j][~torch.isnan(log_labs[:, j])]
        means.append(valid_vals.mean().item())
        stds.append(valid_vals.std().item())
        
    print(f"LAB_MEANS = {means}")
    print(f"LAB_STDS = {stds}")

if __name__ == "__main__":
    main()