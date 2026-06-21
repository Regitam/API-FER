import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0
from torchvision import transforms
from PIL import Image
import io
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

EMOTION_LABELS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise"
]

def load_model():
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        6 
    )

    model.load_state_dict(torch.load("best_efficientnet_fer1200.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
FACE_MODEL_PATH = r"D:\MARIKH 1\fer-deploy\blaze_face_short_range.tflite"

base_options = python.BaseOptions(model_asset_path=FACE_MODEL_PATH)
options = vision.FaceDetectorOptions(base_options=base_options)
face_detector = vision.FaceDetector.create_from_options(options)


def predict_emotion(image_bytes):

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_np = np.array(image)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=img_np
    )

    results = face_detector.detect(mp_image)

    if not results.detections:
        return [{"box": None, "emotion": "no_face", "confidence": 0.0}]

    results_list = []

    h, w, _ = img_np.shape

    for detection in results.detections:

        bbox = detection.bounding_box

        x = int(bbox.origin_x)
        y = int(bbox.origin_y)
        bw = int(bbox.width)
        bh = int(bbox.height)

        pad_x = int(bw * 0.15)
        pad_y = int(bh * 0.15)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)

        face = img_np[y1:y2, x1:x2]

        face_pil = Image.fromarray(face)
        tensor = transform(face_pil).unsqueeze(0)

        with torch.no_grad():
            output = model(tensor)
            probs = torch.softmax(output, dim=1)[0]

            confidence, pred = torch.max(probs, dim=0)

        results_list.append({
            "box": [x1, y1, x2, y2],
            "emotion": EMOTION_LABELS[pred.item()],
            "confidence": float(confidence.item())
        })

    return results_list
    
