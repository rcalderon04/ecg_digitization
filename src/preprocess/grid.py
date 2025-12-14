import cv2
import numpy as np

def remove_grid(image: np.ndarray) -> np.ndarray:
    """
    Detect and suppress grid lines from the ECG image using Otsu's Binarization
    and Morphological operations.
    
    Args:
        image (np.ndarray): Input Grayscale Image (H, W).
        
    Returns:
        np.ndarray: Cleaned Binary Image (H, W).
    """
    # 1. Binarize using Otsu's Thresholding
    # This separates dark pixels (signal/text) from light pixels (background/grid)
    # Binary inverse so signal is white (255) and background is black (0) for morphology
    _, discrete = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 2. Morphological Opening
    # Remove small noise (like thin grid remnants)
    # Kernel size determines the size of noise to remove. (2,2) or (3,3) is usually good.
    kernel = np.ones((2, 2), np.uint8)
    opened = cv2.morphologyEx(discrete, cv2.MORPH_OPEN, kernel)
    
    # 3. Dilate slightly to reconnect signal if broken by opening
    cleaned = cv2.dilate(opened, kernel, iterations=1)
    
    # Return as standard binary (Signal=255, BG=0) 
    # OR invert back if downstream expects dark signal on light BG?
    # Our dataset logic assumed image input to model roughly. 
    # Standard CNNs take floats 0-1.
    # Let's return the processed mask.
    
    return cleaned
