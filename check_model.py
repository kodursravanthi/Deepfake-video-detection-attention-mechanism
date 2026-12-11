import torch

# Load the model file
model = torch.load("deepfake_model.pth", map_location="cpu")

print("Model Content:\n")

# Print model keys
for key in model:
    print(key)