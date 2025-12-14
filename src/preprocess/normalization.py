import cv2
import numpy as np

def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize color and contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).
    Ensures the image is in Grayscale for downstream processing.
    
    Args:
        image (np.ndarray): Input image (H, W, C) or (H, W).
        
    Returns:
        np.ndarray: Normalized Grayscale Image (H, W).
    """
    # 1. Convert to Grayscale if needed
    if len(image.shape) == 3:
        # Check if BGR (cv2 default) or RGB. Assuming BGR input from cv2.imread usually
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # 2. Apply CLAHE
    # create a CLAHE object (Arguments can be tuned. clipLimit=2.0 is standard)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    normalized = clahe.apply(gray)
    
    return normalized
