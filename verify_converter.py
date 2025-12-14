import os
import torch
import numpy as np
from src.converter import ECGConverter

def test_pipeline():
    # 1. Setup
    print("Initializing Converter...")
    # Initialize with default config (random weights since we don't need a trained model for pipeline check)
    converter = ECGConverter(config={'hidden_dim': 512, 'seq_len': 5000})
    
    # 2. Find a synthetic image
    synthetic_dir = 'synthetic_output'
    images = [f for f in os.listdir(synthetic_dir) if f.endswith('.png')]
    if not images:
        print("No synthetic images found to test.")
        return
        
    image_path = os.path.join(synthetic_dir, images[0])
    print(f"Testing on image: {image_path}")
    
    # 3. Convert (with resampling)
    target_fs = 250
    signal = converter.convert(image_path, target_fs=target_fs)
    print(f"Output signal shape: {signal.shape}")
    
    # 4. Verify shape
    # Expected: (12, duration * target_fs)
    # duration is fixed at 10s usually for 5000 samples @ 500Hz
    expected_len = 10 * target_fs
    assert signal.shape == (12, expected_len), f"Expected (12, {expected_len}), got {signal.shape}"
    
    print("Pipeline Verification Successful!")

if __name__ == '__main__':
    test_pipeline()
