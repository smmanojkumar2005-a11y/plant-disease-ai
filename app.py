import os
import torch
import torch.nn as nn
import gradio as gr

from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.models import resnet18
from transformers import CLIPProcessor, CLIPModel

# --------------------------------------------------
# CONFIGURATION - ALL LEAF DISEASE PROJECT
# --------------------------------------------------

MODEL_PATH = "models/disease_classifier_v2_leaf_holdout_best.pth"

CONFIDENCE_THRESHOLD = 0.60
LEAF_THRESHOLD = 0.60
HEALTH_THRESHOLD = 0.60

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Plant Disease AI - All Leaf Version")
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model checkpoint not found: {MODEL_PATH}"
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

classes = checkpoint["classes"]

model = resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(classes)
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()

print("Loading leaf-check model (CLIP)...")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model.eval()
print("Leaf-check model loaded.")

# --- Step 1: Is it a leaf? ---
LEAF_PROMPTS = ["a close-up photo of a plant leaf", "a photo of a plant leaf", "a photo of a plant with leaves", "a photo of plant leaves on a plant"]
NOT_LEAF_PROMPTS = ["a photo of a vehicle, machine, person, building, animal, or object that is not a plant leaf", "a photo of a construction vehicle", "a photo of a yellow JCB excavator construction vehicle", "a photo of a construction site with excavator", "a photo of a person", "a photo of a landscape with no close-up leaf"]
# --- Step 2: Healthy or Diseased? Works for ANY leaf ---
HEALTHY_PROMPTS = ["a healthy green plant leaf with no spots, no yellowing, no disease", "a healthy fresh plant leaf"]
DISEASED_PROMPTS = ["a diseased plant leaf with spots, yellowing, blight or infection", "a plant leaf with disease spots and damage"]

def is_leaf(image):
    inputs = clip_processor(text=LEAF_PROMPTS + NOT_LEAF_PROMPTS, images=image, return_tensors="pt", padding=True).to(DEVICE)
    with torch.inference_mode():
        out = clip_model(**inputs)
        probs = out.logits_per_image.softmax(dim=1)[0]
    leaf_score = probs[:len(LEAF_PROMPTS)].sum().item()
    return leaf_score > LEAF_THRESHOLD, leaf_score

def check_health(image):
    # Returns: "healthy", "diseased", "unclear", healthy_score
    inputs = clip_processor(text=HEALTHY_PROMPTS + DISEASED_PROMPTS, images=image, return_tensors="pt", padding=True).to(DEVICE)
    with torch.inference_mode():
        out = clip_model(**inputs)
        probs = out.logits_per_image.softmax(dim=1)[0]
    healthy_score = probs[:len(HEALTHY_PROMPTS)].sum().item()
    diseased_score = probs[len(HEALTHY_PROMPTS):].sum().item()
    if healthy_score > HEALTH_THRESHOLD:
        return "healthy", healthy_score
    if diseased_score > HEALTH_THRESHOLD:
        return "diseased", healthy_score
    return "unclear", healthy_score

print("Model loaded successfully.")
print("Disease categories:", len(classes))

# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# --------------------------------------------------
# DISEASE PREDICTION - ALL LEAF FLOW
# --------------------------------------------------

def predict_disease(image):

    if image is None:
        return "Please upload a leaf image.", {}

    try:
        image = ImageOps.exif_transpose(image).convert("RGB")

        # STEP 1: Is it a leaf?
        leaf_ok, leaf_score = is_leaf(image)
        if not leaf_ok:
            return "This is not a leaf.\n\nPlease upload a clear photo of a plant leaf.", {}

        # STEP 2: Healthy or Diseased? - Works for ANY leaf
        health_status, healthy_score = check_health(image)

        if health_status == "healthy":
            return (
                "✅ Healthy Leaf\n\n"
                f"Leaf health score: {(healthy_score):.1%}\n\n"
                "No disease spots found.\n"
                "This result works for ANY leaf - money plant, mango, rose, etc.\n"
                "Keep watering normally and check again if spots appear."
            ), {"Healthy leaf": float(healthy_score)}

        # STEP 3: Diseased - Try exact 114 model
        processed_image = transform(image)
        processed_image = processed_image.unsqueeze(0)
        processed_image = processed_image.to(DEVICE)

        with torch.inference_mode():
            outputs = model(processed_image)
            probabilities = torch.softmax(outputs, dim=1)[0]

        top_values, top_indices = torch.topk(
            probabilities,
            k=3
        )

        top_predictions = {}

        for value, index in zip(
            top_values.cpu().tolist(),
            top_indices.cpu().tolist()
        ):
            top_predictions[classes[index]] = float(value)

        best_index = top_indices[0].item()
        best_confidence = top_values[0].item()
        best_disease = classes[best_index]

        # STEP 3a: Confident + in 114 database = Exact disease
        if best_confidence >= CONFIDENCE_THRESHOLD:
            result = (
                "Predicted disease: "
                f"{best_disease}\n\n"
                f"Model confidence: {best_confidence:.1%}\n\n"
                "This is an exact match from the 114 supported diseases."
            )

        # STEP 3b: Diseased but NOT in 114 / low confidence = General result
        # This is the ALL-LEAF part - we don't say "upload clearer image" anymore
        else:
            result = (
                "⚠️ General Result: Diseased Leaf Detected\n\n"
                f"Leaf is diseased, but exact disease not in 114 database.\n"
                f"Closest match: {best_disease} ({best_confidence:.1%})\n\n"
                "This plant may not be in the trained 114 categories "
                "(e.g. money plant, mango, rose, etc.) OR the photo has background / multiple leaves.\n\n"
                "General advice: Remove affected leaves, avoid overhead watering, "
                "check for pests, and keep the plant in good sunlight/airflow."
            )

        return result, top_predictions

    except Exception as error:

        print("Prediction error:", error)

        return (
            f"Could not process this image: {error}",
            {}
        )

# --------------------------------------------------
# GRADIO INTERFACE
# --------------------------------------------------

description = """
Upload ANY plant leaf image to check its health.

**How it works - All Leaf Disease Project:**
1. **Leaf check** - Is this a leaf? Non-leaf images are rejected.
2. **General check** - Healthy or Diseased? Works for ANY leaf (money plant, mango, rose, etc.)
3. **Exact check** - If diseased and in our database, gives exact disease name from 114 categories.

**Supports:**
- ✅ ANY leaf for Healthy / Diseased
- ✅ 114 diseases in detail (tomato, potato, apple, citrus, corn, etc.)
- ❌ Non-leaf photos are rejected

Important:
- The confidence score is not a guarantee of correctness.
- For plants outside the 114, you get a General Result, not a fake exact disease.
"""

with gr.Blocks(title="Plant Disease AI - All Leaf") as demo:

    gr.Markdown(
        "# Plant Disease Detection AI - All Leaf"
    )

    gr.Markdown(description)

    with gr.Row():

        with gr.Column():

            image_input = gr.Image(
                type="pil",
                label="Upload Plant Leaf Image"
            )

            predict_button = gr.Button(
                "Detect Disease",
                variant="primary"
            )

        with gr.Column():

            result_output = gr.Textbox(
                label="Prediction Result",
                lines=10
            )

            confidence_output = gr.Label(
                label="Top 3 Predictions",
                num_top_classes=3
            )

    predict_button.click(
        fn=predict_disease,
        inputs=image_input,
        outputs=[
            result_output,
            confidence_output
        ]
    )

    gr.Markdown(
        "Plant Disease AI | All Leaf Disease Project"
    )

# --------------------------------------------------
# START APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), share=False)
