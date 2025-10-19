# Pneumonia Detection (ConvNeXt + PyTorch)

This project uses transfer learning with a **ConvNeXt-Tiny** model to classify **chest X-ray images** as **Normal** or **Pneumonia**.

## Dataset
Chest X-ray images from Kaggle: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

## Approach
- Transfer learning with pretrained ConvNeXt
- Grayscale images converted to 3 channels
- Final classification layer replaced for binary prediction
- Trained using PyTorch

## Requirements
```
pip install torch torchvision timm matplotlib kaggle
```

## Training
After preparing the dataset folders (`train/` and `test/`), run the training script to fine-tune the model.

## Goal
Detect pneumonia from X-ray images using deep learning.

---
Simple project for educational purposes.

