import json
import os

# collect the case IDs
all_images = os.listdir('../data/FLARE22_Preprocessed/images')
cases = sorted(list(set([img.split('_slice')[0] for img in all_images])))

train_split = cases[:40]
val_split = cases[40:45]
test_split = cases[45:]

split_data = {
    "train": train_split,
    "val": val_split,
    "test": test_split
}

with open('../split_metadata.json', 'w') as f:
    json.dump(split_data, f, indent=4)

print(f"The split process is complete.: {len(train_split)} Train, {len(val_split)} Val, {len(test_split)} Test cases.")