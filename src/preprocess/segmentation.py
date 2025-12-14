import cv2
import numpy as np

def segment_leads(image: np.ndarray, layout: str = '3x4') -> dict:
    """
    Identify and extract bounding boxes for each lead in the ECG image based on standard layouts.
    
    Args:
        image: Input image (H, W).
        layout: String describing layout (e.g. '3x4' means 3 rows, 4 columns).
        
    Returns:
        dict: Mapping of lead_name -> image_crop.
    """
    leads = {}
    h, w = image.shape[:2]
    
    # Standard 12-Lead Order in 3x4 layout (columns x rows usually printed as 4 columns of 3 leads?)
    # Actually, widely used format "3x4" often implies 3 rows by 4 columns?
    # Let's assume standard:
    # Col 1: I, II, III
    # Col 2: aVR, aVL, aVF
    # Col 3: V1, V2, V3
    # Col 4: V4, V5, V6
    # This effectively is 4 columns, 3 rows.
    
    if layout == '3x4': # Interpreted as 4 columns x 3 rows
        rows = 3
        cols = 4
        
        # Lead names row by row, or col by col?
        # Standard: 
        # I   aVR V1  V4
        # II  aVL V2  V5
        # III aVF V3  V6
        lead_names = [
            ['I', 'aVR', 'V1', 'V4'],
            ['II', 'aVL', 'V2', 'V5'],
            ['III', 'aVF', 'V3', 'V6']
        ]
        
        row_h = h // rows
        col_w = w // cols
        
        for r in range(rows):
            for c in range(cols):
                name = lead_names[r][c]
                y1 = r * row_h
                y2 = (r + 1) * row_h
                x1 = c * col_w
                x2 = (c + 1) * col_w
                
                # Crop and store
                leads[name] = image[y1:y2, x1:x2]
                
    else:
        # Fallback: Return full image as 'full'
        leads['full'] = image
        
    return leads
