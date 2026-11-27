import os
import sys
import torch
import gradio as gr
from timeit import default_timer as timer
from typing import Tuple, Dict

# Add the model directory to python path so we can import model.py
sys.path.insert(0, "demos/foodvision_big/")
from model import create_effnetb2_model

# Setup class names using the correct path
class_names_path = "demos/foodvision_big/class_names.txt"
with open(class_names_path, "r") as f:
    class_names = [food_name.strip() for food_name in f.readlines()]

# Model & transform Preparation
effnetb2, effnetb2_transforms = create_effnetb2_model(num_classes=101)

# Load saved weights from correct path
effnetb2.load_state_dict(
    torch.load(
        "models/effnetb2_feature_extractor_food101_20_percent.pth",
        map_location=torch.device("cpu")
    )
)

# Predict function
def predict(img) -> Tuple[Dict, float]:
    # Start the timer
    start_time = timer()
    
    # Transform the target image and add a batch dimension
    img = effnetb2_transforms(img).unsqueeze(0)
    
    # Put model into evaluation mode and turn on inference mode
    effnetb2.eval()
    with torch.inference_mode():
        # Pass the transformed image through the model and turn the prediction logits into prediction probabilities
        pred_probs = torch.softmax(effnetb2(img), dim=1)
    
    # Create a prediction label and prediction probability dictionary for each prediction class
    pred_labels_and_probs = {class_names[i]: float(pred_probs[0][i]) for i in range(len(class_names))}
    
    # Calculate the prediction time
    end_time = timer()
    pred_time = round(end_time - start_time, 5)
    
    # Return the prediction dictionary and prediction time 
    return pred_labels_and_probs, pred_time

# Gradio App
title = "FoodVision Big 🍔👁"
description = "An EfficientNetB2 feature extractor computer vision model to classify images of food into 101 different classes."
article = "Created at [09. PyTorch Model Deployment](https://www.learnpytorch.io/09_pytorch_model_deployment/)."

# Create examples list from "demos/foodvision_big/examples" directory
example_list = [["demos/foodvision_big/examples/" + example] for example in os.listdir("demos/foodvision_big/examples")]

# Create Gradio interface 
demo = gr.Interface(
    fn=predict, 
    inputs=gr.Image(type="pil"),
    outputs=[
        gr.Label(num_top_classes=5, label="Predictions"),
        gr.Number(label="Prediction time (s)"),
    ],
    examples=example_list,
    title=title,
    description=description,
    article=article,
)

# Launch the app!
demo.launch()
