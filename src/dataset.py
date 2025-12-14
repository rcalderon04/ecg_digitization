import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
from src.preprocess import segment_leads, correct_deformation, remove_grid, normalize_image, estimate_units

class ECGDataset(Dataset):
    def __init__(self, data_dir, csv_file, transform=None, sampling_rate=100, leads=['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']):
        """
        Args:
            data_dir (string): Directory with all the images.
            csv_file (string): Path to the csv file with annotations (train.csv).
            transform (callable, optional): Optional transform to be applied on a sample.
            sampling_rate (int): Target sampling rate for the output signal.
            leads (list): List of leads to extract/predict.
        """
        self.data_dir = data_dir
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        self.sampling_rate = sampling_rate
        self.leads = leads
        self.image_types = ['0001', '0003', '0004', '0005', '0006', '0009', '0010', '0011', '0012']

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        row = self.df.iloc[idx]
        patient_id = str(row['id'])
        
        # Determine sampling rate and signal length from metadata if needed
        # For this competition, we might need to resample everything to a common frequency
        
        # Load Signal (Ground Truth)
        signal_path = os.path.join(self.data_dir, 'train', patient_id, f"{patient_id}.csv")
        try:
            signal_df = pd.read_csv(signal_path)
            # Select required leads
            signal = signal_df[self.leads].values

            # We must ensure fixed length for batching
            target_len = 5000 
            
            signal = torch.tensor(signal, dtype=torch.float32)

            # Check for NaNs or Infs in signal
            if torch.isnan(signal).any() or torch.isinf(signal).any():
                signal = torch.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)

            # Transpose to (Channels, Sequence_Length) -> (12, L)
            signal = signal.transpose(0, 1)
            
            # Interpolate to target_len
            # Input to interpolate needs to be (Batch, Channels, Length), so unsqueeze
            signal = signal.unsqueeze(0) 
            signal = torch.nn.functional.interpolate(signal, size=target_len, mode='linear', align_corners=False)
            signal = signal.squeeze(0)
            
        except FileNotFoundError:
            # Handle missing signal file
            target_len = 5000
            signal = torch.zeros((len(self.leads), target_len), dtype=torch.float32)
            print(f"Warning: Signal file not found for {patient_id}")

        # Load Image
        # Randomly select one of the available image types for robustness during training
        # Or iterate? For now, let's pick random to simulate augmentation
        import random
        img_suffix = random.choice(self.image_types)
        img_name = f"{patient_id}-{img_suffix}.png"
        img_path = os.path.join(self.data_dir, 'train', patient_id, img_name)
        
        # Fallback if specific type doesn't exist
        if not os.path.exists(img_path):
             # Try finding ANY png
             available_pngs = [f for f in os.listdir(os.path.join(self.data_dir, 'train', patient_id)) if f.endswith('.png')]
             if available_pngs:
                 img_path = os.path.join(self.data_dir, 'train', patient_id, available_pngs[0])
             else:
                 # Should fail hard or return dummy?
                 raise FileNotFoundError(f"No images found for {patient_id}")

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # --- Modular Preprocessing Pipeline ---
        # 1. Normalization
        image = normalize_image(image)
        # 2. Deformation Correction
        image = correct_deformation(image)
        # 3. Grid Removal
        image = remove_grid(image)
        # 4. Calibration
        scale = estimate_units(image)
        # 5. Segmentation (if we were cropping leads, we'd do it here)
        # leads = segment_leads(image)
        # -------------------------------------

        if self.transform:
            image = self.transform(image)
        
        return image, signal
