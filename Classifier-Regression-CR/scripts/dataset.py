import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
from parameters import *  # assuming you define params here


class CircleDataset(Dataset):
    def __init__(self, params, length=1000):
        """
        params: object with attributes height, width, channels
        length: number of samples in dataset
        """
        self.height = params.height
        self.width = params.width
        self.channels = params.channels
        self.length = length
        self.colors = params.colors
        
    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Start with black background
        img = np.zeros((self.height, self.width, self.channels), dtype=np.uint8)

        # Random radius and center
        radius = np.random.randint(5, min(self.height, self.width) // 4)
        center = (
            np.random.randint(radius, self.width - radius),
            np.random.randint(radius, self.height - radius)
        )

        # Pick a random color
        color_idx = np.random.randint(0, len(self.colors))
        color = self.colors[color_idx]

        # Draw circle
        cv2.circle(img, center, radius, color, -1)

        # Convert to torch tensor (C,H,W)
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        sample = {
            "image": img_tensor,
            "color": torch.tensor(color_idx, dtype=torch.long),
            "radius": torch.tensor(radius, dtype=torch.float32),
            "location": torch.tensor(center, dtype=torch.float32)  # (x,y)
        }

        return sample


    
