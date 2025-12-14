import cv2
import numpy as np

def correct_deformation(image: np.ndarray) -> np.ndarray:
    """
    Detect and correct rotation/skew in the ECG image using Hough Line Transform.
    
    Args:
        image (np.ndarray): Input Image (H, W).
        
    Returns:
        np.ndarray: Rotated Image (H, W).
    """
    # 1. Edge Detection
    # Using Canny edge detector
    edges = cv2.Canny(image, 50, 150, apertureSize=3)
    
    # 2. Line Detection
    # Probabilistic Hough Transform to find line segments
    # threshold=100, minLineLength=100 (look for long grid/border lines)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=100, maxLineGap=10)
    
    if lines is None:
        return image # No lines found, cannot correct
    
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        # Calculate angle in degrees
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        
        # We assume the image is mostly upright, so lines should be near 0 or 90
        # If angle is near 0 (horizontal)
        if -45 < angle < 45:
            angles.append(angle)
        # If angle is near 90 or -90 (vertical)
        elif angle > 45:
            angles.append(angle - 90)
        elif angle < -45:
            angles.append(angle + 90)
            
    if not angles:
        return image
        
    # 3. Calculate Scale of Rotation
    # Median is robust to outliers
    median_angle = np.median(angles)
    
    # No correction needed if very small skew
    if abs(median_angle) < 0.5:
        return image
        
    # 4. Rotate Image
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    
    return rotated
