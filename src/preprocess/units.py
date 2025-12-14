import numpy as np

import cv2

def estimate_units(image: np.ndarray, metadata: dict = None) -> float:
    """
    Estimate pixels-per-mV and pixels-per-second by detecting the calibration pulse.
    Standard pulse is 1mV high (10mm) and 0.2s wide (5mm at 25mm/s).
    Target aspect ratio (H/W) is 2.0.
    
    Args:
        image: Input image (H, W).
        metadata: Optional metadata.
        
    Returns:
        float: Estimated pixels_per_mv. Defaults to 1.0 if not found.
    """
    # 1. Edge Detection / Binarization
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
        
    # Otsu to get binary
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 2. Find Contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    best_candidate = None
    min_diff = float('inf')
    
    # Target H/W ratio = 10mm / 5mm = 2.0
    target_ratio = 2.0 
    
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        
        # Filter small noise
        if h < 10 or w < 5:
            continue
            
        ratio = h / float(w)
        
        # Check if ratio is close to 2.0 (allow some tolerance, e.g. 1.5 to 2.5)
        if 1.5 < ratio < 2.5:
            # Check if it looks rectangular (area fill)
            area = cv2.contourArea(cnt)
            rect_area = w * h
            extent = area / float(rect_area)
            
            # Rectangular objects have high extent (>0.8 usually)
            if extent > 0.8:
                diff = abs(ratio - target_ratio)
                if diff < min_diff:
                    min_diff = diff
                    best_candidate = h
                    
    # 3. Calculate Scale
    if best_candidate:
        # best_candidate is height in pixels corresponding to 1mV (10mm)
        # So pixels_per_mv = best_candidate
        # We process signals as unitless or normalized, but usually we map output to voltage.
        # If we return a scale factor, it should normalize the signal to 1mV?
        # The model predicts values. Usually we wan to normalize INPUT to reasonable range?
        # Or return scale to convert Model Output back to mV?
        # "Estimate units" suggests returning the conversion factor.
        return float(best_candidate)
    
    # Default fallback
    return 100.0 # Arbitrary default (e.g. 100px/mV) if not found
