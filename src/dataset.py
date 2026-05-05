import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset


class MedSAMDataset(Dataset):
    def __init__(self, root_dir, case_list, transform=None):
        self.root_dir = root_dir
        self.case_list = case_list
        self.transform = transform
        self.image_dir = os.path.join(root_dir, 'images')
        self.label_dir = os.path.join(root_dir, 'labels')

        # Filter only segments belonging to the specified case list (train/val/test).
        all_imgs = sorted(os.listdir(self.image_dir))
        self.img_files = [f for f in all_imgs if f.startswith(tuple(case_list))]

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_name = self.img_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.label_dir, img_name)

        # Read the image and the mask.
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # SAM expects RGB
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # 1. Find existing organ IDs (excluding background 0)
        unique_labels = np.unique(mask)
        unique_labels = unique_labels[unique_labels > 0]

        # 2. Select a random organ (MedSAM strategy)
        if len(unique_labels) > 0:
            target_id = np.random.choice(unique_labels)
        else:
            # If there are no organs in the mask, target the background.
            target_id = 0

            # 3. Create Binary Mask: Only the selected organ is 1, the rest are 0.
        binary_mask = np.where(mask == target_id, 1, 0).astype(np.uint8)

        # 4. Remove the binding box (for the selected specific organ).
        y_indices, x_indices = np.where(binary_mask > 0)
        if len(x_indices) > 0:
            x_min, x_max = np.min(x_indices), np.max(x_indices)
            y_min, y_max = np.min(y_indices), np.max(y_indices)

            # Add some padding to box
            bbox = np.array([x_min, y_min, x_max, y_max])
        else:
            bbox = np.array([0, 0, 0, 0])

        # Turn into PyTorch format
        img_tensor = torch.tensor(image).permute(2, 0, 1).float()  # [C, H, W]
        mask_tensor = torch.tensor(binary_mask).unsqueeze(0).float()  # [1, H, W]
        bbox_tensor = torch.tensor(bbox).float()

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "bbox": bbox_tensor,
            "label_id": target_id,
            "case_id": img_name
        }