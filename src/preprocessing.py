
from torchvision import transforms


# ImageNet normalization parameters
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transform(image_size=224):
    """
    Define image preprocessing and data augmentation
    for the training dataset.

    Args:
        image_size (int): Target image size.

    Returns:
        torchvision.transforms.Compose
    """

    train_transform = transforms.Compose([

        # Resize images to a consistent size
        transforms.Resize((image_size, image_size)),

        # Data augmentation
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),

        # Convert image to PyTorch tensor
        transforms.ToTensor(),

        # Normalize using ImageNet statistics
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])

    return train_transform


def get_test_transform(image_size=224):
    """
    Define deterministic preprocessing for validation
    and testing datasets.

    No random data augmentation is applied.

    Args:
        image_size (int): Target image size.

    Returns:
        torchvision.transforms.Compose
    """

    test_transform = transforms.Compose([

        # Resize images
        transforms.Resize((image_size, image_size)),

        # Convert image to tensor
        transforms.ToTensor(),

        # Normalize images
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])

    return test_transform


def denormalize_image(image):
    """
    Reverse ImageNet normalization for visualization.

    Args:
        image (torch.Tensor): Normalized image tensor
                              with shape (C, H, W).

    Returns:
        torch.Tensor: Image tensor with values in [0, 1].
    """

    import torch

    mean = torch.tensor(
        IMAGENET_MEAN,
        device=image.device
    ).view(3, 1, 1)

    std = torch.tensor(
        IMAGENET_STD,
        device=image.device
    ).view(3, 1, 1)

    image = image * std + mean

    return torch.clamp(image, 0, 1)

