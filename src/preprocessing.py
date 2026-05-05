import os
import nibabel as nib
import numpy as np
import cv2
from tqdm import tqdm

# paths
img_dir = '../data/FLARE22Train/images'
label_dir = '../data/FLARE22Train/labels'
output_dir = '../data/FLARE22_Preprocessed'
os.makedirs(f"{output_dir}/images", exist_ok=True)
os.makedirs(f"{output_dir}/labels", exist_ok=True)

# parameters
HU_MIN, HU_MAX = -160, 240


def preprocess_flares():
    image_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.nii.gz')])

    for img_file in tqdm(image_files):
        # Match the file names
        case_id = img_file.replace("_0000.nii.gz", "")
        label_file = f"{case_id}.nii.gz"

        # loading
        img_path = os.path.join(img_dir, img_file)
        label_path = os.path.join(label_dir, label_file)

        img_nifti = nib.load(img_path).get_fdata()
        label_nifti = nib.load(label_path).get_fdata()

        # Axial plane slicing
        num_slices = img_nifti.shape[2]

        for i in range(num_slices):
            slice_img = img_nifti[:, :, i]
            slice_label = label_nifti[:, :, i]

            # select only slices containing organs
            if np.any(slice_label > 0):
                # 1. HU Clipping
                slice_img = np.clip(slice_img, HU_MIN, HU_MAX)

                # 2. Normalization [0, 255]
                slice_img = ((slice_img - HU_MIN) / (HU_MAX - HU_MIN) * 255).astype(np.uint8)

                # 3. 3-Channel RGB Conversion
                slice_rgb = cv2.merge([slice_img, slice_img, slice_img])

                # save
                out_name = f"{case_id}_slice{i:03d}.png"
                cv2.imwrite(os.path.join(output_dir, 'images', out_name), slice_rgb)
                cv2.imwrite(os.path.join(output_dir, 'labels', out_name), slice_label.astype(np.uint8))


if __name__ == "__main__":
    preprocess_flares()