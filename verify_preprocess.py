import cv2
import os
import matplotlib.pyplot as plt
import numpy as np

from src.preprocess import normalize_image, remove_grid, correct_deformation, segment_leads, estimate_units

def verify_modules():
    # 1. Load an Image (Synthetic)
    synthetic_dir = 'synthetic_output'
    images = [f for f in os.listdir(synthetic_dir) if f.endswith('.png')]
    if not images:
        print("No synthetic images found to test.")
        return
        
    image_path = os.path.join(synthetic_dir, images[0])
    print(f"Testing on: {image_path}")
    
    # Load Image
    image = cv2.imread(image_path)
    if image is None:
        print("Failed to load image.")
        return
        
    print(f"Original Shape: {image.shape}")
    
    # 2. Normalization
    print("\n--- Testing Normalization ---")
    normalized = normalize_image(image)
    print(f"Normalized Shape: {normalized.shape}")
    assert len(normalized.shape) == 2, "Normalization should return grayscale"
    
    # 3. Grid Removal
    print("\n--- Testing Grid Removal ---")
    clean = remove_grid(normalized)
    print(f"Grid Removed Shape: {clean.shape}")
    assert clean.dtype == np.uint8, "Result should be uint8"
    
    # 4. Deformation
    print("\n--- Testing Deformation Correction ---")
    corrected = correct_deformation(clean)
    print(f"Corrected Shape: {corrected.shape}")
    
    # 5. Units
    print("\n--- Testing Unit Estimation ---")
    px_per_mv = estimate_units(corrected)
    print(f"Estimated px/mV: {px_per_mv}")
    
    # 6. Segmentation
    print("\n--- Testing Segmentation (3x4) ---")
    leads = segment_leads(corrected, layout='3x4')
    print(f"Found leads: {list(leads.keys())}")
    for name, roi in leads.items():
        print(f"  Lead {name} Shape: {roi.shape}")
        assert roi.size > 0, f"Lead {name} crop is empty"
        
    print("\nVerification Complete: All modules ran successfully.")

if __name__ == '__main__':
    verify_modules()
