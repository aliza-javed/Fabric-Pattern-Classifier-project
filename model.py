"""Shared pieces: the neural network and the image transforms."""
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

IMAGE_SIZE = 224
# Standard ImageNet colour statistics: the pretrained network expects images
# normalised with these values.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_model(num_classes, pretrained=True, freeze_backbone=True):
    """MobileNetV3-Small with a new final layer for our fabric classes.

    Transfer learning: the network already learned to see edges, lines and
    textures on 1 million ImageNet photos. We keep that knowledge (the
    "backbone") and only train a new last layer to recognise fabric patterns.
    """
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)

    if not pretrained:
        # MobileNetV3 updates its BatchNorm statistics very slowly
        # (momentum 0.01). That is fine for pretrained weights, but from
        # scratch the statistics never catch up, so speed them up.
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.momentum = 0.1

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def train_transforms():
    """Random changes to training photos so the model sees more variety
    (data augmentation). Small colour changes only: colour is not what
    decides the pattern, but we don't want to distort it too much."""
    return transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transforms():
    """Fixed resizing for validation and prediction (no randomness)."""
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE + 32),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def save_checkpoint(model, classes, path):
    torch.save({"state_dict": model.state_dict(), "classes": classes}, path)


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device)
    classes = checkpoint["classes"]
    model = build_model(len(classes), pretrained=False, freeze_backbone=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, classes
