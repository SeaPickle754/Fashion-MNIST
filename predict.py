import torch
from PIL import Image
import torchvision.transforms as transforms
import model as modelDef

# -----------------------------
# 1. Class names (CIFAR-10)
# -----------------------------
labels = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]

# -----------------------------
# 2. Load model
# -----------------------------
def load_model(path="model2.pth"):
    model = modelDef.SimpleNN()  # Must match training architecture
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


# -----------------------------
# 3. Image preprocessing
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),

    # Include only if used during training
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    )
])


def preprocess_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = transform(img)

    # Add batch dimension
    img = img.unsqueeze(0)  # (1, 3, 32, 32)

    return img


# -----------------------------
# 4. Predict function
# -----------------------------
def predict(image_path, model):
    img = preprocess_image(image_path)

    with torch.no_grad():
        output = model(img)
        pred = torch.argmax(output, dim=1).item()

    return pred


# -----------------------------
# 5. Main
# -----------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python predict.py path_to_image.png")
        exit()

    image_path = sys.argv[1]

    model = load_model("model.pth")

    pred_idx = predict(image_path, model)

    print("Prediction:", labels[pred_idx])