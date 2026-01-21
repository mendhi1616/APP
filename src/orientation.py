import os
import torch
import torchvision
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2


CLASSES = ['profile_ok', 'ventral', 'dorsal', 'other']


MODEL = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


MODEL_PATH = os.getenv("ORIENTATION_MODEL_PATH", "orientation_model.pth")

def load_model():
    """
    Loads the ResNet18 model adapted for 4 classes.
    """
    global MODEL
    if MODEL is not None:
        return MODEL

    try:



        model = torchvision.models.resnet18(weights=None)


        num_ftrs = model.fc.in_features
        model.fc = torch.nn.Linear(num_ftrs, len(CLASSES))


        if os.path.exists(MODEL_PATH):
            state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
            model.load_state_dict(state_dict)
            print(f"Loaded orientation model from {MODEL_PATH}")
        else:
            print(f"Warning: Orientation model weights not found at {MODEL_PATH}. CNN disabled (rules only).")
            MODEL = None
            return None

        model.to(DEVICE)
        model.eval()
        MODEL = model
    except Exception as e:
        print(f"Error loading orientation model: {e}")
        MODEL = None

    return MODEL

def classify_orientation(image: np.ndarray) -> tuple:
    """
    Classifies the orientation of a tadpole image.
    Input: RGB/BGR numpy array (cropped tadpole image)
    Output: (label, probability)
    """
    model = load_model()
    if model is None:
        return "unknown", 0.0


    try:

        if image.ndim == 3 and image.shape[2] == 3:
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)


        pil_img = Image.fromarray(img_rgb)


        preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        input_tensor = preprocess(pil_img)
        input_batch = input_tensor.unsqueeze(0).to(DEVICE) # Create a mini-batch as expected by the model

        with torch.no_grad():
            output = model(input_batch)


        probabilities = torch.nn.functional.softmax(output[0], dim=0)


        prob, cat_id = torch.max(probabilities, 0)

        label = CLASSES[cat_id.item()]
        probability = prob.item()

        return label, probability

    except Exception as e:
        print(f"Error during orientation classification: {e}")
        return "error", 0.0


def infer_orientation(
    eye1,
    eye2,
    status_eyes: str,
    image_crop: np.ndarray = None,
    use_cnn_fallback: bool = True,
):
    """
    Règles simples en priorité:
    - 1 oeil fiable -> profile_ok
    - 2 yeux fiables -> dorsal/ventral via CNN si dispo, sinon 'dorsal' par défaut
    - 0 oeil -> CNN si dispo, sinon 'other'
    Retour: (label, confidence, method)
    """
    n_eyes = int(eye1 is not None) + int(eye2 is not None)


    if n_eyes == 1:
        return "profile_ok", 0.95, "rules_eyes"

    if n_eyes == 2 and status_eyes == "Success":

        if use_cnn_fallback and image_crop is not None:
            lab, prob = classify_orientation(image_crop)

            if lab == "profile_ok":
                return "dorsal", 0.70, "rules_2eyes_override"
            return lab, float(prob), "cnn_on_2eyes"

        return "dorsal", 0.70, "rules_2eyes_default"


    if use_cnn_fallback and image_crop is not None:
        lab, prob = classify_orientation(image_crop)
        return lab, float(prob), "cnn_fallback"

    return "other", 0.0, "unknown"
