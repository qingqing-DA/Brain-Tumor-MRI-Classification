
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def predict_model(model, data_loader, device=None):
    """
    Generate predictions and probabilities using a trained model.

    Args:
        model: Trained PyTorch model.
        data_loader: Test DataLoader.
        device: CPU or CUDA device.

    Returns:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        y_prob: Predicted class probabilities.
    """

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    device = torch.device(device)

    model = model.to(device)
    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for images, labels in data_loader:

            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(images)

            # Convert logits into probabilities
            probabilities = torch.softmax(outputs, dim=1)

            # Get predicted class
            predictions = torch.argmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    if len(all_labels) == 0:
        raise ValueError("The evaluation DataLoader is empty.")

    y_true = np.asarray(all_labels)
    y_pred = np.asarray(all_predictions)
    y_prob = np.asarray(all_probabilities)

    return y_true, y_pred, y_prob


def calculate_metrics(y_true, y_pred, class_names):
    """
    Calculate classification performance metrics.

    Metrics:
        - Accuracy
        - Precision
        - Recall
        - F1-score

    Both macro and weighted averages are calculated.
    """

    labels = list(range(len(class_names)))

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision_macro": precision_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "precision_weighted": precision_score(
            y_true,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=0
        ),

        "recall_weighted": recall_score(
            y_true,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=0
        ),

        "f1_weighted": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=0
        )
    }

    return metrics


def evaluate_model(
    model,
    data_loader,
    class_names,
    model_name="model",
    device=None,
    save_dir=None
):
    """
    Evaluate a trained model on a dataset.

    Args:
        model: Trained PyTorch model.
        data_loader: Evaluation DataLoader.
        class_names: List of class names.
        model_name: Name used in output files.
        device: CPU or CUDA device.
        save_dir: Optional directory for saving evaluation results.

    Returns:
        Dictionary containing:
            - metrics
            - classification_report
            - confusion_matrix
            - y_true
            - y_pred
            - y_prob
    """

    # Generate predictions
    y_true, y_pred, y_prob = predict_model(
        model=model,
        data_loader=data_loader,
        device=device
    )

    # Calculate metrics
    metrics = calculate_metrics(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names
    )

    # Detailed classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    # Print results
    print(f"\nEvaluation Results: {model_name}")
    print("-" * 50)

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")

    print("\nClassification Report:")
    print(report_df.round(4))

    results = {
        "model_name": model_name,
        "metrics": metrics,
        "classification_report": report_df,
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob
    }

    # Save evaluation outputs
    if save_dir is not None:

        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save metrics
        metrics_df = pd.DataFrame([{
            "model": model_name,
            **metrics
        }])

        metrics_df.to_csv(
            save_dir / f"{model_name}_metrics.csv",
            index=False
        )

        # Save classification report
        report_df.to_csv(
            save_dir / f"{model_name}_classification_report.csv"
        )

        # Save confusion matrix
        cm_df = pd.DataFrame(
            cm,
            index=class_names,
            columns=class_names
        )

        cm_df.to_csv(
            save_dir / f"{model_name}_confusion_matrix.csv"
        )

        # Save individual predictions
        predictions_df = pd.DataFrame({
            "true_label": [
                class_names[i] for i in y_true
            ],
            "predicted_label": [
                class_names[i] for i in y_pred
            ],
            "correct": y_true == y_pred
        })

        for i, class_name in enumerate(class_names):
            predictions_df[f"prob_{class_name}"] = y_prob[:, i]

        predictions_df.to_csv(
            save_dir / f"{model_name}_predictions.csv",
            index=False
        )

        print(f"\nResults saved to: {save_dir}")

    return results


def compare_models(results_list, save_path=None):
    """
    Compare evaluation metrics from multiple models.

    Args:
        results_list: List of evaluation result dictionaries.
        save_path: Optional CSV output path.

    Returns:
        pandas DataFrame containing model comparisons.
    """

    comparison_data = []

    for results in results_list:

        row = {
            "model": results["model_name"],
            **results["metrics"]
        }

        comparison_data.append(row)

    comparison_df = pd.DataFrame(comparison_data)

    print("\nModel Performance Comparison")
    print("-" * 50)

    print(comparison_df.round(4))

    if save_path is not None:

        save_path = Path(save_path)
        save_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        comparison_df.to_csv(
            save_path,
            index=False
        )

        print(f"\nComparison saved to: {save_path}")

    return comparison_df

