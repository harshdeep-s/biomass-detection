from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import resnet18
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- Load Grass Classifier Model ----------
def load_grass_classifier():
    model_path = "./grass_classifier.pth"
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

# ---------- Load Biomass Model ----------
def load_biomass_model():
    model_path = "./train.pt"
    model = models.googlenet(aux_logits=False, init_weights=True)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

# ---------- Grass Prediction Function ----------
def predict_grass(image_path, model):
    class_names = ['grassfalse', 'grasstrue']
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image_tensor)
        _, predicted = torch.max(output, 1)

    prediction = class_names[predicted.item()]
    print(f"Grass Prediction: {prediction}")
    return prediction

# ---------- Biomass Prediction Function ----------
def predict_biomass(image_path, model):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        biomass = output.item()

    print(f"Predicted biomass: {biomass:.2f} kg/m²")
    return biomass

def main():
    image_path = "./images/IMG_03.jpg" 

    if not os.path.exists(image_path):
        print(" Image not found.")
        return

    grass_model = load_grass_classifier()
    biomass_model = load_biomass_model()

    grass_result = predict_grass(image_path, grass_model)

    if grass_result == "grasstrue":
        predict_biomass(image_path, biomass_model)
    else:
        print(" No grass detected. Skipping biomass prediction.")

# ---------- Run ----------
if __name__ == "__main__":
    main()
