---
title: FoodVision Big
emoji: 🍕
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.32.0
python_version: '3.12'
app_file: app.py
pinned: false
license: mit
---

# FoodVision Big 🍕

An end-to-end computer vision web application built with **PyTorch** and **Gradio** that classifies food images across **101 distinct dishes** from the **Food-101** dataset.

## Model Details
* **Architecture:** EfficientNet-B2 (`torchvision.models.efficientnet_b2`) feature extractor with a custom 101-class linear classifier head (`Dropout(p=0.3)` + `Linear(1408, 101)`).
* **Training Data:** Trained on 20% of the Food-101 dataset (15,150 training images and 5,050 test images across 101 food classes) for 5 epochs.
* **Performance:** ~58.1% Top-1 test accuracy across 101 classes.

## How to Use
1. Upload a photo of any dish from the 101 supported Food-101 categories, or click one of the preloaded sample images at the bottom of the interface.
2. Click **Submit** to view the top 5 predicted dishes along with their confidence probabilities and inference time.