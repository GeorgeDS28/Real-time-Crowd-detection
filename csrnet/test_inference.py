#test_inference.py
import torch
from PIL import Image
from torchvision import transforms

from model import CSRNet


# --------------------------------------------------
# Configuration
# --------------------------------------------------

IMAGE_PATH = "csrnet/data/test.jpeg"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# Load image
# --------------------------------------------------

image = Image.open(IMAGE_PATH).convert("RGB")

print("Input image size:", image.size)


# --------------------------------------------------
# Preprocess image
# --------------------------------------------------

transform = transforms.Compose([
    transforms.ToTensor(),
])

input_tensor = transform(image).unsqueeze(0)

print("Input tensor shape:", input_tensor.shape)


# --------------------------------------------------
# Load CSRNet
# --------------------------------------------------

model = CSRNet(load_vgg_weights=True)
model = model.to(DEVICE)

model.eval()


# --------------------------------------------------
# Run inference
# --------------------------------------------------

input_tensor = input_tensor.to(DEVICE)

with torch.no_grad():
    density_map = model(input_tensor)


# --------------------------------------------------
# Calculate estimated count
# --------------------------------------------------

count = density_map.sum().item()


# --------------------------------------------------
# Results
# --------------------------------------------------

print("Density map shape:", density_map.shape)
print("Estimated crowd count:", count)
print("CSRNet inference test successful.")