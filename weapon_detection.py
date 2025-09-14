import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
import cv2
import numpy as np

# Load the pretrained model
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 2)  # Binary classification
model.load_state_dict(torch.load("model/weapon_classifier.pth", map_location='cpu'))
model.eval()

# Transform input frame
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Open webcam
cap = cv2.VideoCapture(0)

LABELS = ["No Weapon", "Weapon"]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Prepare image
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)
        pred = torch.argmax(output, 1).item()

    # Show label
    label = LABELS[pred]
    color = (0, 0, 255) if label == "Weapon" else (0, 255, 0)
    cv2.putText(frame, f"Detected: {label}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Weapon Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
