import os
import sys
import cv2
import numpy as np
from tqdm import tqdm
import scipy.stats

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.preprocess import normalize_image, remove_grid, correct_deformation

def calculate_image_stats(image_path, apply_preprocess=False):
    """
    Compute statistics for a single image.
    If apply_preprocess is True, runs the preprocessing pipeline first.
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None
            
        if apply_preprocess:
            img = normalize_image(img)
            img = remove_grid(img)
            img = correct_deformation(img)
        else:
            # Just convert to grayscale for fair comparison of stats
            if len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
        # Metrics
        # 1. Mean Intensity
        mean_intensity = np.mean(img)
        # 2. Standard Deviation (Contrast)
        std_intensity = np.std(img)
        # 3. Entropy
        # Histogram calculation
        hist = cv2.calcHist([img], [0], None, [256], [0, 256])
        hist = hist.ravel() / hist.sum()
        logs = np.log2(hist + 1e-7)
        entropy = -np.sum(hist * logs)
        
        return {
            'mean': mean_intensity,
            'std': std_intensity,
            'entropy': entropy
        }
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Calculate Preprocessing Robustness Metrics")
    parser.add_argument('--data_dir', type=str, default='synthetic_output', help='Directory containing images')
    args = parser.parse_args()
    
    if not os.path.exists(args.data_dir):
        print(f"Directory not found: {args.data_dir}")
        return

    images = [os.path.join(args.data_dir, f) for f in os.listdir(args.data_dir) if f.endswith('.png')]
    if not images:
        print("No png images found.")
        return
        
    print(f"Analyzing {len(images)} images...")
    
    raw_stats = {'mean': [], 'std': [], 'entropy': []}
    proc_stats = {'mean': [], 'std': [], 'entropy': []}
    
    print("Computing stats for RAW images...")
    for img_path in tqdm(images):
        s = calculate_image_stats(img_path, apply_preprocess=False)
        if s:
            for k in raw_stats:
                raw_stats[k].append(s[k])
                
    print("Computing stats for PREPROCESSED images...")
    for img_path in tqdm(images):
        s = calculate_image_stats(img_path, apply_preprocess=True)
        if s:
            for k in proc_stats:
                proc_stats[k].append(s[k])
                
    # Aggregate
    print("\n--- ROBUSTNESS REPORT ---")
    print(f"{'Metric':<15} | {'Raw Var':<12} | {'Proc Var':<12} | {'Reduction %':<12}")
    print("-" * 60)
    
    metrics = ['mean', 'std', 'entropy']
    for m in metrics:
        # We look at the VARIANCE of the metric across the dataset.
        # Lower variance means the dataset is more consistent (robust).
        raw_var = np.var(raw_stats[m])
        proc_var = np.var(proc_stats[m])
        
        reduction = (raw_var - proc_var) / raw_var * 100 if raw_var > 0 else 0.0
        
        print(f"{m.capitalize() + ' Var':<15} | {raw_var:.2f}         | {proc_var:.2f}         | {reduction:.1f}%")

    print("\nInterpretation:")
    print(" - Positive Reduction % means the preprocessed dataset is MORE CONSISTENT.")
    print(" - For example, 'Mean Var' reduction means brightness levels are more similar across images.")
    print(" - 'Entropy Var' reduction means information density is more standardized.")

if __name__ == '__main__':
    main()
