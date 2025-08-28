import cv2
import os
import numpy as np
import torch

def save_rgb_image(sample, save_path):
    """
    Save an RGB image from dataset sample to a file.

    Args:
        sample (dict): Dictionary containing "image".
                       image can be a torch.Tensor (C,H,W) or numpy (H,W,C).
        save_path (str): Path to save image (e.g., "output/image.png").
    """
    image = sample["image"][0]

    # Convert torch tensor → numpy (H,W,C)
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
        if image.ndim == 3 and image.shape[0] in [1,3]:  # C,H,W
            image = np.transpose(image, (1, 2, 0))  # → H,W,C

    # Ensure uint8 (0–255)
    if image.dtype != np.uint8:
        image = (image * 255).clip(0,255).astype(np.uint8)

    # Convert RGB → BGR for OpenCV
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Ensure directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    cv2.imwrite(save_path, image_bgr)
