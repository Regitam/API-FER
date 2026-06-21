import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0
from torchvision import transforms
from PIL import Image
import io
import os

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "best_efficientnet_fer1200.pth")

# =====================
# PREPROCESSING
# =====================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# =====================
# LOAD MODEL
# =====================
def load_model():
    model = efficientnet_b0(pretrained=False)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        6
    )

    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model
# load sekali saja (biar tidak reload tiap request)
model = load_model()

# =====================
# PREDICT FUNCTION
# =====================
def predict_emotion(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    image = transform(image)
    image = image.unsqueeze(0)

    with torch.no_grad():
        output = model(image)
        probabilities = torch.softmax(output, dim=1)
        confidence = torch.max(probabilities).item()
        pred = torch.argmax(output, dim=1)

    emotions = [
        "angry",
        "disgust",
        "fear",
        "happy",
        "neutral",
        "sad",
        "surprise"
    ]

    
    return emotions[pred.item()], round(confidence, 4)
