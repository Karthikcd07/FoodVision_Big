# FoodVision Big 🍕

🚀 **Live Demo:** [Try FoodVision Big on Hugging Face Spaces](https://huggingface.co/spaces/cdkarthik/FoodVision_Big)

An end-to-end deep learning image classification application built with **PyTorch**, **Torchvision**, and **Gradio** that identifies **101 distinct culinary dishes** from the **Food-101** dataset, deployed on **Hugging Face Spaces** using **ZeroGPU** acceleration.

---

## Overview

Scaling up from a 3-class prototype (*FoodVision Mini*), **FoodVision Big** leverages transfer learning to classify complex, visually overlapping food imagery across all 101 Food-101 categories. Users can upload their own food photos or select from preloaded sample images to receive real-time Top-5 class probability predictions alongside per-image inference latency.

---

## Model & Training Pipeline

* **Backbone Architecture:** Pretrained **EfficientNet-B2** (`EfficientNet_B2_Weights.DEFAULT`) feature extractor with frozen base convolutional layers (`requires_grad = False`).
* **Custom Classifier Head:** Multi-class classification head tailored for 101 outputs (`nn.Dropout(p=0.3)` followed by `nn.Linear(in_features=1408, out_features=101)`).
* **Data Augmentation & Regularization:** Trained on a stratified 20% subset of Food-101 using `TrivialAugmentWide` for spatial/lighting invariance, paired with `CrossEntropyLoss(label_smoothing=0.1)` and the `Adam` optimizer (`lr=1e-3`).
* **Inference Optimization:** Runs forward passes under `torch.inference_mode()` with `@spaces.GPU` dynamic hardware allocation for fast GPU-accelerated inference on Hugging Face Spaces.

---

## Repository Structure

```text
FoodVision_Big/
├── app.py                                                     # Gradio UI and @spaces.GPU inference pipeline
├── model.py                                                   # Modular EfficientNet-B2 model factory & transforms
├── class_names.txt                                            # Alphabetically indexed list of 101 food classes
├── effnetb2_feature_extractor_food101_20_percent.pth          # Serialized PyTorch model weights (Git LFS)
├── examples/                                                  # Curated sample food images for testing
└── requirements.txt                                           # Runtime dependencies
