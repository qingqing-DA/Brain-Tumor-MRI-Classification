
import torch.nn as nn
from torchvision import models


class BrainTumorCNN(nn.Module):
    """
    Custom Convolutional Neural Network for
    Brain Tumor MRI Image Classification.

    Architecture:
        Conv2D -> BatchNorm -> ReLU -> MaxPool
        Conv2D -> BatchNorm -> ReLU -> MaxPool
        Conv2D -> BatchNorm -> ReLU -> MaxPool
        Conv2D -> BatchNorm -> ReLU -> MaxPool
        Adaptive Average Pooling
        Dropout
        Fully Connected Layer
    """

    def __init__(self, num_classes=4):
        super(BrainTumorCNN, self).__init__()

        # Feature extraction layers
        self.features = nn.Sequential(

            # Convolutional Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Convolutional Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Convolutional Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Convolutional Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        # Global feature aggregation
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classification layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = self.classifier(x)

        return x


def create_resnet18(num_classes=4, pretrained=True):
    """
    Create a ResNet18 model for brain tumor classification.

    Args:
        num_classes (int): Number of output classes.
        pretrained (bool): Whether to use ImageNet pretrained weights.

    Returns:
        torch.nn.Module: ResNet18 classification model.
    """

    if pretrained:
        weights = models.ResNet18_Weights.DEFAULT
    else:
        weights = None

    # Load ResNet18
    model = models.resnet18(weights=weights)

    # Replace the original classification layer
    in_features = model.fc.in_features

    model.fc = nn.Linear(
        in_features,
        num_classes
    )

    return model


def get_model(model_name, num_classes=4, pretrained=True):
    """
    Initialize a model based on its name.

    Supported models:
        - cnn
        - resnet18
    """

    model_name = model_name.lower()

    if model_name == "cnn":
        return BrainTumorCNN(num_classes=num_classes)

    elif model_name == "resnet18":
        return create_resnet18(
            num_classes=num_classes,
            pretrained=pretrained
        )

    else:
        raise ValueError(
            f"Unsupported model name: {model_name}. "
            "Choose 'cnn' or 'resnet18'."
        )

