
from pathlib import Path
import json
import copy

import pandas as pd
import torch
import torch.nn as nn


def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device
):
    """
    Train the model for one epoch.

    Returns:
        Average training loss and accuracy.
    """

    model.train()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        # Calculate statistics
        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        predictions = torch.argmax(outputs, dim=1)

        correct_predictions += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


def validate_one_epoch(
    model,
    val_loader,
    criterion,
    device
):
    """
    Evaluate model performance on the validation dataset.

    No gradient calculation or parameter updates are performed.
    """

    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(images)

            # Calculate loss
            loss = criterion(outputs, labels)

            # Calculate predictions
            predictions = torch.argmax(outputs, dim=1)

            batch_size = labels.size(0)

            running_loss += loss.item() * batch_size

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += batch_size

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


def train_model(
    model,
    train_loader,
    val_loader,
    class_names,
    model_name="cnn",
    num_epochs=15,
    learning_rate=0.001,
    weight_decay=0.0001,
    device=None,
    save_dir="outputs/model_results",
    scheduler_patience=3
):
    """
    Train a deep learning model and save the best checkpoint.

    Args:
        model: PyTorch model.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        class_names: List of class names.
        model_name: Model identifier, such as cnn or resnet18.
        num_epochs: Number of training epochs.
        learning_rate: Initial learning rate.
        weight_decay: L2 regularization parameter.
        device: CPU or CUDA device.
        save_dir: Directory for saving model outputs.
        scheduler_patience: Scheduler patience.

    Returns:
        model: Model with the best validation-loss weights.
        history: Dictionary containing training metrics.
    """

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    device = torch.device(device)

    model = model.to(device)

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model_name = model_name.lower()

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.1,
        patience=scheduler_patience
    )

    # Training history
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "learning_rate": []
    }

    best_val_loss = float("inf")
    best_epoch = 0

    best_model_state = None

    checkpoint_path = save_dir / f"{model_name}_best_model.pth"

    print(f"Starting training: {model_name}")
    print(f"Device: {device}")
    print(f"Number of epochs: {num_epochs}")

    for epoch in range(num_epochs):

        # Training
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        # Validation
        val_loss, val_accuracy = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        # Update learning rate
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        # Record metrics
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        history["learning_rate"].append(current_lr)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        # Save the model with the lowest validation loss
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch + 1

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

            checkpoint = {
                "model_state_dict": best_model_state,
                "class_names": list(class_names),
                "num_classes": len(class_names),
                "model_name": model_name,
                "epoch": best_epoch,
                "best_val_loss": best_val_loss
            }

            torch.save(
                checkpoint,
                checkpoint_path
            )

            print("Best model checkpoint saved.")

    # Restore the best model weights
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # Save training history
    history_df = pd.DataFrame(history)

    history_path = save_dir / f"{model_name}_training_history.csv"

    history_df.to_csv(
        history_path,
        index=False
    )

    # Save training metadata
    metadata = {
        "model_name": model_name,
        "num_epochs": num_epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "class_names": list(class_names),
        "num_classes": len(class_names),
        "checkpoint_path": str(checkpoint_path)
    }

    metadata_path = save_dir / f"{model_name}_training_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nTraining completed.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Checkpoint saved to: {checkpoint_path}")

    return model, history


def load_trained_model(
    model,
    checkpoint_path,
    device=None,
    expected_class_names=None
):
    """
    Load trained model weights from a checkpoint.

    Args:
        model: Initialized model with matching architecture.
        checkpoint_path: Path to saved checkpoint.
        device: CPU or CUDA device.
        expected_class_names: Optional expected class order.

    Returns:
        Loaded model and checkpoint metadata.
    """

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    device = torch.device(device)

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device
        )

    saved_classes = checkpoint.get("class_names")

    if (
        expected_class_names is not None
        and saved_classes is not None
        and list(expected_class_names) != list(saved_classes)
    ):
        raise ValueError(
            "Checkpoint class order does not match expected class order."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    return model, checkpoint

