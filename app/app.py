
import json
import os

import torch
import torch.nn as nn
from flask import Flask, jsonify, request
from PIL import Image
from torchvision import models, transforms


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model.pt")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image preprocessing must match the training configuration.
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Load training metrics
with open(METRICS_PATH, "r") as file:
    metrics = json.load(file)


# Load the trained checkpoint
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

classes = checkpoint["classes"]

# Recreate the ResNet-50 architecture
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))

state_dict = checkpoint["model_state_dict"]

# Handle checkpoints saved using DataParallel
if all(key.startswith("module.") for key in state_dict):
    state_dict = {
        key.replace("module.", "", 1): value
        for key, value in state_dict.items()
    }

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

print("Model loaded successfully!")
print("Device:", DEVICE)
print("Number of classes:", len(classes))


@app.route("/accuracy", methods=["GET"])
def get_accuracy():
    return jsonify(metrics)


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded. Use field name 'image'."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No image selected."}), 400

    try:
        image = Image.open(file.stream).convert("RGB")
        image_tensor = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)

            confidence, predicted_index = torch.max(probabilities, dim=1)

        label = classes[predicted_index.item()]

        return jsonify({
            "label": label,
            "confidence": round(confidence.item(), 4)
        })

    except Exception as error:
        return jsonify({"error": str(error)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
