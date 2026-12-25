
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from sklearn.model_selection import train_test_split

from src.preprocessing import (
    get_train_transform,
    get_test_transform
)


def load_image_datasets(
    data_dir,
    image_size=224,
    validation_size=0.2,
    random_seed=42
):
    """
    Load MRI images and create training, validation, and test datasets.

    Expected directory structure:

    data/
        raw/
            Training/
                glioma/
                meningioma/
                notumor/
                pituitary/
            Testing/
                glioma/
                meningioma/
                notumor/
                pituitary/

    The original Training directory is split into training and validation.
    The Testing directory remains independent for final evaluation.
    """

    data_dir = Path(data_dir)

    train_dir = data_dir / "Training"
    test_dir = data_dir / "Testing"

    if not train_dir.exists():
        raise FileNotFoundError(
            f"Training directory not found: {train_dir}"
        )

    if not test_dir.exists():
        raise FileNotFoundError(
            f"Testing directory not found: {test_dir}"
        )

    # Define image transformations
    train_transform = get_train_transform(image_size)
    test_transform = get_test_transform(image_size)

    # Load training images with augmentation
    full_train_dataset = datasets.ImageFolder(
        root=str(train_dir),
        transform=train_transform
    )

    # Load another copy without random augmentation for validation
    validation_dataset = datasets.ImageFolder(
        root=str(train_dir),
        transform=test_transform
    )

    # Load independent test dataset
    test_dataset = datasets.ImageFolder(
        root=str(test_dir),
        transform=test_transform
    )

    class_names = full_train_dataset.classes
    num_classes = len(class_names)

    # Make sure training and test class mappings are identical
    if test_dataset.classes != class_names:
        raise ValueError(
            "Training and testing class names or class order do not match."
        )

    # Extract labels for stratified splitting
    labels = [label for _, label in full_train_dataset.samples]
    indices = list(range(len(full_train_dataset)))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=validation_size,
        random_state=random_seed,
        stratify=labels
    )

    # Create subsets
    train_subset = Subset(
        full_train_dataset,
        train_indices
    )

    val_subset = Subset(
        validation_dataset,
        val_indices
    )

    return {
        "train_dataset": train_subset,
        "val_dataset": val_subset,
        "test_dataset": test_dataset,
        "class_names": class_names,
        "num_classes": num_classes
    }


def create_data_loaders(
    datasets_dict,
    batch_size=32,
    num_workers=0,
    random_seed=42
):
    """
    Create PyTorch DataLoaders for training, validation, and testing.
    """

    generator = torch.Generator()
    generator.manual_seed(random_seed)

    train_loader = DataLoader(
        datasets_dict["train_dataset"],
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator
    )

    val_loader = DataLoader(
        datasets_dict["val_dataset"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        datasets_dict["test_dataset"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader
    }


def get_dataset_summary(datasets_dict):
    """
    Generate a simple summary of dataset sizes and class information.
    """

    summary = {
        "training_images": len(datasets_dict["train_dataset"]),
        "validation_images": len(datasets_dict["val_dataset"]),
        "testing_images": len(datasets_dict["test_dataset"]),
        "num_classes": datasets_dict["num_classes"],
        "class_names": datasets_dict["class_names"]
    }

    return summary
