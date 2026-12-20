from data.dataloader import VOCDataset

# Load the training dataset
dataset = VOCDataset(split="train")

# Get the first sample
image, target = dataset[0]

# Display basic information
print("\nImage information:")
print("Image size:", image.size)
print("Image mode:", image.mode)

print("\nTarget information:")
print("Image ID:", target["image_id"])
print("Number of objects:", len(target["boxes"]))

print("\nBounding boxes:")
print(target["boxes"])

print("\nLabels:")
print(target["labels"])

print("\nDifficult:")
print(target["difficult"])

print("\nTruncated:")
print(target["truncated"])

# Check consistency
assert len(target["boxes"]) == len(target["labels"])
assert len(target["boxes"]) == len(target["difficult"])
assert len(target["boxes"]) == len(target["truncated"])

print("\nAll checks passed!")