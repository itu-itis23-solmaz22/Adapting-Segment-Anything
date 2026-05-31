import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset


class SegformerDataset(Dataset):
    def __init__(self, root_dir, case_list, target_size=(512, 512)):
        self.root_dir = root_dir
        self.case_list = case_list
        self.target_size = target_size # Force a uniform target size (e.g., 512x512)
        self.image_dir = os.path.join(root_dir, 'images')
        self.label_dir = os.path.join(root_dir, 'labels')

        all_imgs = sorted(os.listdir(self.image_dir))
        self.img_files = [f for f in all_imgs if f.startswith(tuple(case_list))]

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_name = self.img_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.label_dir, img_name)

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # --- FIX 1: Explicitly Resize Image and Mask ---
        # Using INTER_LINEAR for images and INTER_NEAREST to keep masks binary
        image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST)

        unique_labels = np.unique(mask)
        unique_labels = unique_labels[unique_labels > 0]

        if len(unique_labels) > 0:
            target_id = 1
        else:
            target_id = 0

        binary_mask = np.where(mask == target_id, 1, 0).astype(np.uint8)

        y_indices, x_indices = np.where(binary_mask > 0)
        if len(x_indices) > 0:
            x_min, x_max = np.min(x_indices), np.max(x_indices)
            y_min, y_max = np.min(y_indices), np.max(y_indices)
            bbox = np.array([x_min, y_min, x_max, y_max])
        else:
            bbox = np.array([0, 0, 0, 0])

        # --- FIX 2: Normalize Image Pixels to [0.0, 1.0] ---
        # ImageNet standardization (mean & std) is highly recommended here:
        img_scaled = image.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_normalized = (img_scaled - mean) / std

        # Convert to PyTorch format
        img_tensor = torch.tensor(img_normalized).permute(2, 0, 1).float()  # [C, H, W]
        mask_tensor = torch.tensor(binary_mask).unsqueeze(0).float()        # [1, H, W]
        bbox_tensor = torch.tensor(bbox).float()

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "bbox": bbox_tensor,
            "label_id": target_id,
            "case_id": img_name
        }