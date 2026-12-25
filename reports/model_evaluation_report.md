# Model Evaluation Report
## Brain Tumor MRI Classification Using Deep Learning

## 1. Overview

This report evaluates and compares two deep learning models developed for four-class brain MRI image classification:

- Custom Convolutional Neural Network (CNN)
- ResNet18 Transfer Learning

Both models were implemented using PyTorch and evaluated on an independent test dataset containing 1,600 MRI images.

The objective of this evaluation is to assess classification performance, compare model effectiveness, identify class-specific weaknesses, and investigate potential improvements.

## 2. Evaluation Dataset

The independent Testing dataset contains 1,600 MRI images across four categories.

| Class | Number of Images |
|---|---:|
| Glioma | 400 |
| Meningioma | 400 |
| No Tumor | 400 |
| Pituitary | 400 |
| **Total** | **1,600** |

Each category contains an equal number of images, providing a balanced test dataset.

The testing dataset was not used during model training or validation-based checkpoint selection.

## 3. Evaluation Metrics

The following metrics were used to evaluate classification performance.

### 3.1 Accuracy

Accuracy measures the proportion of correctly classified images among all test images.

### 3.2 Precision

Precision measures the proportion of correctly predicted positive samples among all samples predicted as a particular class.

### 3.3 Recall

Recall measures the proportion of correctly identified actual samples belonging to a particular class.

### 3.4 F1-score

F1-score is the harmonic mean of precision and recall.

### 3.5 Macro and Weighted Averages

- **Macro Average:** Calculates the average metric across all classes, treating each class equally.
- **Weighted Average:** Calculates the average metric while accounting for the number of samples in each class.

Because the test dataset is balanced, macro and weighted averages provide useful complementary perspectives.

## 4. Overall Model Performance

Both models were evaluated using the same independent test dataset.

| Evaluation Metric | Custom CNN | ResNet18 |
|---|---:|---:|
| Accuracy | **81.75%** | 79.50% |
| Precision (Macro) | **82.32%** | 79.54% |
| Recall (Macro) | **81.75%** | 79.50% |
| F1-score (Macro) | **81.58%** | 78.76% |
| F1-score (Weighted) | **81.58%** | 78.76% |

### Key Findings

- Custom CNN achieved 81.75% test accuracy.
- ResNet18 achieved 79.50% test accuracy.
- Custom CNN achieved a higher macro F1-score than ResNet18.
- The custom CNN demonstrated better overall classification performance in this experiment.

The results suggest that the custom CNN was more effective than the frozen-feature-extractor ResNet18 configuration on this particular dataset.

## 5. Class-Level Performance Analysis

Recall was examined for each category to understand how effectively each model identified actual samples belonging to that class.

| Class | Custom CNN Recall | ResNet18 Recall |
|---|---:|---:|
| Glioma | 70.25% | 68.00% |
| Meningioma | 76.75% | 59.00% |
| No Tumor | 99.25% | 98.25% |
| Pituitary | 80.75% | 92.75% |

### 5.1 Glioma

Both models showed relatively lower recall for Glioma compared with No Tumor.

This suggests that identifying Glioma images remains a challenge and requires further investigation into image features and classification errors.

### 5.2 Meningioma

The custom CNN achieved 76.75% recall, compared with 59.00% for ResNet18.

This represents a substantial performance difference between the two approaches for this category.

### 5.3 No Tumor

Both models performed very well in identifying images without tumors.

Custom CNN achieved 99.25% recall, while ResNet18 achieved 98.25%.

### 5.4 Pituitary

ResNet18 achieved 92.75% recall, outperforming the custom CNN at 80.75%.

This indicates that ResNet18 performed better at identifying Pituitary images, despite having lower overall test accuracy.

## 6. Confusion Matrix Analysis

Confusion matrices were generated to examine the relationship between actual and predicted labels.

The confusion matrix helps identify:

- Correctly classified images.
- False positive predictions.
- False negative predictions.
- Categories that are frequently confused with one another.

The results demonstrate that model performance varies across categories.

The relatively lower Glioma and Meningioma recall values suggest that these categories deserve additional attention in future experiments.

### Visualization

**ResNet18 Confusion Matrix**

![ResNet18 Confusion Matrix](../outputs/figures/resnet18_confusion_matrix.png)

**Custom CNN and ResNet18 Confusion Matrices**

![CNN and ResNet18 Confusion Matrices](../outputs/figures/cnn_resnet18_confusion_matrices.png)

## 7. Model Comparison

### 7.1 Custom CNN

Strengths:

- Higher overall test accuracy.
- Higher macro precision, recall, and F1-score.
- Better recall for Glioma, Meningioma, and No Tumor compared with ResNet18.

Limitations:

- Lower Pituitary recall than ResNet18.
- Some categories remain more difficult to classify.
- Further regularization and hyperparameter optimization may improve generalization.

### 7.2 ResNet18 Transfer Learning

Strengths:

- Uses ImageNet-pretrained feature representations.
- Higher Pituitary recall than the custom CNN.
- Provides a useful transfer learning baseline.

Limitations:

- Lower overall test accuracy than the custom CNN.
- Lower Meningioma recall.
- The feature extraction layers were frozen, limiting adaptation to MRI-specific features.

### 7.3 Overall Comparison

The custom CNN achieved better overall performance in this experiment.

However, ResNet18 performed better for the Pituitary category.

These findings demonstrate that model effectiveness can vary depending on the image category and the training strategy.

## 8. Error Analysis

Misclassified predictions were examined using the saved per-image prediction results.

The following file contains the true labels, predicted labels, and prediction confidence for both models:

`outputs/model_results/test_set_predictions.csv`

Potential areas for further investigation include:

- Visual inspection of misclassified MRI images.
- Analysis of frequently confused categories.
- Examination of image quality and variation.
- Comparison of model confidence on correct and incorrect predictions.
- Investigation of class-specific feature representations.

A more detailed error analysis may help identify opportunities to improve classification performance.

## 9. Discussion

The experimental comparison shows that the custom CNN outperformed the frozen-feature-extractor ResNet18 model on the independent test dataset.

Although ResNet18 benefits from pretrained ImageNet weights, its feature extraction layers were not fine-tuned for the target MRI dataset.

One possible explanation for the results is that the custom CNN learned task-specific visual representations directly from the MRI training images.

However, additional experiments are needed before drawing broader conclusions about the relative effectiveness of custom CNN architectures and transfer learning.

The class-level results also demonstrate why relying exclusively on accuracy can be misleading.

For example, ResNet18 achieved higher Pituitary recall, while the custom CNN achieved better recall for Meningioma.

Therefore, multiple evaluation metrics and confusion matrix analysis are important for understanding model behavior.

## 10. Limitations

Several limitations should be considered:

1. Only two model configurations were evaluated.
2. ResNet18 used a frozen feature extractor rather than full fine-tuning.
3. The evaluation was conducted on one supplied dataset.
4. External validation across different imaging sources was not performed.
5. The models have not been clinically validated.
6. Further investigation is needed to understand class-specific misclassification patterns.

## 11. Future Improvements

Potential future experiments include:

- Fine-tuning selected ResNet18 layers.
- Evaluating EfficientNet and DenseNet architectures.
- Optimizing learning rates, batch sizes, and regularization parameters.
- Investigating alternative MRI-specific data augmentation strategies.
- Applying Grad-CAM for model interpretability.
- Performing external dataset validation.
- Conducting more detailed analysis of misclassified samples.

## 12. Conclusion

The evaluation compared a custom CNN and an ImageNet-pretrained ResNet18 model using an independent test dataset of 1,600 brain MRI images.

The custom CNN achieved 81.75% accuracy and 81.58% macro F1-score, outperforming ResNet18, which achieved 79.50% accuracy and 78.76% macro F1-score.

Although the custom CNN demonstrated better overall performance, ResNet18 achieved higher recall for Pituitary images.

The experiment highlights the importance of evaluating multiple performance metrics, analyzing class-specific results, and investigating model misclassifications.

This project demonstrates practical experience in deep learning model evaluation, comparative experimentation, data analysis, and performance visualization using Python and PyTorch.

## 13. Reproducibility and Result Files

The evaluation results are stored in the following project directory:

```text
outputs/
└── model_results/
    ├── model_comparison_metrics.csv
    ├── cnn_classification_report.csv
    ├── resnet18_classification_report.csv
    ├── test_set_predictions.csv
    ├── evaluation_summary.json
    └── checkpoints/
        ├── best_cnn_model.pth
        └── best_resnet18_model.pth
```

The evaluation visualizations are stored in:

```text
outputs/
└── figures/
    ├── model_comparison.png
    ├── cnn_resnet18_confusion_matrices.png
    └── resnet18_confusion_matrix.png
```

**Frameworks and Libraries:**

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

**Note:** This project is intended for educational and research purposes. The models are not clinically validated and should not be used for medical diagnosis.
