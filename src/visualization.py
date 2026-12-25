
from pathlib import Path
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image

from sklearn.metrics import confusion_matrix

from src.preprocessing import denormalize_image


def plot_class_distribution(
    class_names,
    class_counts,
    title="Dataset Class Distribution",
    save_path=None
):
    """
    Visualize the number of images in each class.

    Args:
        class_names: List of class names.
        class_counts: List or array of class sample counts.
        title: Plot title.
        save_path: Optional figure output path.
    """

    df = pd.DataFrame({
        "Class": class_names,
        "Image Count": class_counts
    })

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=df,
        x="Class",
        y="Image Count"
    )

    plt.title(title)
    plt.xlabel("Class")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=20)
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()


def plot_sample_images(
    dataset,
    class_names=None,
    num_images=12,
    save_path=None
):
    """
    Display sample images from a PyTorch dataset.

    Images are denormalized before visualization.

    Args:
        dataset: PyTorch Dataset or Subset.
        class_names: List of class names.
        num_images: Number of images to display.
        save_path: Optional figure output path.
    """

    if len(dataset) == 0:
        raise ValueError("Dataset is empty.")

    num_images = min(num_images, len(dataset))

    indices = np.linspace(
        0,
        len(dataset) - 1,
        num_images,
        dtype=int
    )

    columns = 4
    rows = math.ceil(num_images / columns)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(14, 3.5 * rows)
    )

    axes = np.array(axes).reshape(-1)

    for ax, index in zip(axes, indices):

        image, label = dataset[index]

        image = denormalize_image(image)

        image = image.permute(1, 2, 0).cpu().numpy()

        ax.imshow(image)

        if class_names is not None:
            label_name = class_names[label]
        else:
            label_name = str(label)

        ax.set_title(label_name)
        ax.axis("off")

    for ax in axes[num_images:]:
        ax.axis("off")

    plt.suptitle("Sample MRI Images", fontsize=15)
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()


def plot_training_history(
    history,
    model_name="model",
    save_dir=None
):
    """
    Plot training and validation loss and accuracy curves.

    Args:
        history: Dictionary returned by train_model().
        model_name: Model name.
        save_dir: Optional directory for saving figures.
    """

    required_keys = [
        "train_loss",
        "val_loss",
        "train_accuracy",
        "val_accuracy"
    ]

    for key in required_keys:
        if key not in history:
            raise KeyError(f"Missing training history key: {key}")

    epochs = range(1, len(history["train_loss"]) + 1)

    # Training and validation loss
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["train_loss"],
        marker="o",
        label="Training Loss"
    )

    plt.plot(
        epochs,
        history["val_loss"],
        marker="o",
        label="Validation Loss"
    )

    plt.title(f"{model_name} - Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        plt.savefig(
            save_dir / f"{model_name}_training_loss.png",
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()
    plt.close()

    # Training and validation accuracy
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["train_accuracy"],
        marker="o",
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        history["val_accuracy"],
        marker="o",
        label="Validation Accuracy"
    )

    plt.title(f"{model_name} - Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_dir:
        plt.savefig(
            save_dir / f"{model_name}_training_accuracy.png",
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()
    plt.close()


def plot_confusion_matrix(
    y_true,
    y_pred,
    class_names,
    model_name="model",
    normalize=False,
    save_path=None
):
    """
    Visualize the confusion matrix.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        class_names: List of class names.
        model_name: Model name.
        normalize: Whether to normalize matrix by true class.
        save_path: Optional figure output path.
    """

    labels = list(range(len(class_names)))

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)

        cm_display = np.divide(
            cm.astype(float),
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0
        )

        fmt = ".2f"
        title = f"{model_name} - Normalized Confusion Matrix"

    else:
        cm_display = cm
        fmt = "d"
        title = f"{model_name} - Confusion Matrix"

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()

    return cm


def plot_model_comparison(
    comparison_df,
    metrics=None,
    save_path=None
):
    """
    Compare multiple models using evaluation metrics.

    Args:
        comparison_df: DataFrame returned by compare_models().
        metrics: Metrics to visualize.
        save_path: Optional figure output path.
    """

    if metrics is None:
        metrics = [
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro"
        ]

    missing_metrics = [
        metric for metric in metrics
        if metric not in comparison_df.columns
    ]

    if missing_metrics:
        raise ValueError(
            f"Missing metrics in comparison DataFrame: {missing_metrics}"
        )

    plot_df = comparison_df.melt(
        id_vars="model",
        value_vars=metrics,
        var_name="Metric",
        value_name="Score"
    )

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=plot_df,
        x="Metric",
        y="Score",
        hue="model"
    )

    plt.title("Model Performance Comparison")
    plt.xlabel("Evaluation Metric")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=15)
    plt.legend(title="Model")
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()


def plot_per_class_metrics(
    results_list,
    class_names,
    save_path=None
):
    """
    Compare precision, recall, and F1-score for each class.

    Args:
        results_list: List of dictionaries returned by evaluate_model().
        class_names: List of class names.
        save_path: Optional figure output path.
    """

    metric_names = ["precision", "recall", "f1-score"]

    rows = []

    for results in results_list:

        report_df = results["classification_report"]

        for class_name in class_names:

            for metric in metric_names:

                rows.append({
                    "class": class_name,
                    "metric": metric,
                    "score": report_df.loc[class_name, metric],
                    "model": results["model_name"]
                })

    plot_df = pd.DataFrame(rows)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(17, 5)
    )

    for ax, metric in zip(axes, metric_names):

        metric_df = plot_df[
            plot_df["metric"] == metric
        ]

        sns.barplot(
            data=metric_df,
            x="class",
            y="score",
            hue="model",
            ax=ax
        )

        ax.set_title(metric.title())
        ax.set_ylim(0, 1)
        ax.set_xlabel("Class")
        ax.set_ylabel("Score")
        ax.tick_params(axis="x", rotation=25)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()


def plot_prediction_examples(
    image_paths,
    y_true,
    y_pred,
    class_names,
    num_images=12,
    save_path=None
):
    """
    Display MRI images with true and predicted labels.

    Args:
        image_paths: List of original image file paths.
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        class_names: List of class names.
        num_images: Number of images to display.
        save_path: Optional figure output path.
    """

    if not (
        len(image_paths) == len(y_true) == len(y_pred)
    ):
        raise ValueError(
            "Image paths, true labels, and predictions must have equal length."
        )

    if len(image_paths) == 0:
        raise ValueError("No prediction examples available.")

    num_images = min(num_images, len(image_paths))

    indices = np.linspace(
        0,
        len(image_paths) - 1,
        num_images,
        dtype=int
    )

    columns = 4
    rows = math.ceil(num_images / columns)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, 4 * rows)
    )

    axes = np.array(axes).reshape(-1)

    for ax, index in zip(axes, indices):

        image = Image.open(
            image_paths[index]
        ).convert("RGB")

        true_label = class_names[y_true[index]]
        predicted_label = class_names[y_pred[index]]

        ax.imshow(image)

        status = (
            "Correct"
            if y_true[index] == y_pred[index]
            else "Incorrect"
        )

        ax.set_title(
            f"True: {true_label}\n"
            f"Predicted: {predicted_label}\n"
            f"{status}"
        )

        ax.axis("off")

    for ax in axes[num_images:]:
        ax.axis("off")

    plt.suptitle("Model Prediction Examples", fontsize=15)
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()

