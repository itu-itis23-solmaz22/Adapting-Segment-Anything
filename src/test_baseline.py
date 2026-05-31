import torch
import numpy as np
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamPredictor
from dataset import MedSAMDataset
import json
from tqdm import tqdm

# 1. preperation
device = "cuda" if torch.cuda.is_available() else "cpu"

model_type = "vit_b"
checkpoint = "../checkpoints/sam_vit_b_01ec64.pth"

# upload the model
sam = sam_model_registry[model_type](checkpoint=checkpoint)
sam.to(device)
predictor = SamPredictor(sam)

# 2. dataset ( using training set)
with open('../split_metadata.json', 'r') as f:
    splits = json.load(f)

test_dataset = MedSAMDataset("../data/FLARE22_Preprocessed", splits['test'])


def calculate_dice(pred, target):
    smooth = 1e-5
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)


# 3. visualization
dice_scores = []

for i in range(10):  # first 10 sample
    sample = test_dataset[i]
    image = sample["image"].permute(1, 2, 0).numpy().astype(np.uint8)
    mask = sample["mask"].squeeze().numpy()
    bbox = sample["bbox"].numpy()

    # SAM Predictor takes the image
    predictor.set_image(image)

    # take prediction with bbox
    masks, scores, _ = predictor.predict(
        box=bbox,
        multimask_output=False
    )

    pred_mask = masks[0]
    dice = calculate_dice(pred_mask, mask)
    dice_scores.append(dice)

    print(f"Slice {i} - Organ ID: {sample['label_id']} - Dice: {dice:.4f}")

print(f"\nAverage Zero-shot Dice Score: {np.mean(dice_scores):.4f}")