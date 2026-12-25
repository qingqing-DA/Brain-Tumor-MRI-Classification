# Model Training Analysis

## 1. Overview

This report analyzes the training process and validation performance of two deep learning models developed for four-class brain tumor MRI image classification:

- **Custom Convolutional Neural Network (CNN)**
- **ResNet18 with Transfer Learning**

The objective was to compare a CNN architecture built from scratch with a pretrained ResNet18 model and evaluate their learning behavior on the validation dataset.

Both models were implemented using PyTorch and trained using the same training and validation datasets.

## 2. Experimental Setup

### 2.1 Dataset

The dataset contains four MRI image categories:

- Glioma
- Meningioma
- No Tumor
- Pituitary

The dataset was divided into training, validation, and testing sets. Model training and hyperparameter selection were based on the training and validation sets. The independent testing set was reserved for final model evaluation.

| Dataset | Number of Images |
|---|---:|
| Training | 4,480 |
| Validation | 1,120 |
| Testing | 1,600 |
| **Total** | **7,200** |

### 2.2 Training Configuration

Both models used the following common settings:

| Parameter | Configuration |
|---|---|
| Deep Learning Framework | PyTorch |
| Optimizer | Adam |
| Loss Function | Cross-Entropy Loss |
| Batch Size | 32 |
| Weight Decay | 0.0001 |
| Random Seed | 42 |
| Input Image Size | 224 × 224 |
| Number of Classes | 4 |

The learning rates and training epochs differed between the two models.

| Configuration | Custom CNN | ResNet18 |
|---|---:|---:|
| Learning Rate | 0.001 | 0.0001 |
| Training Epochs | 15 | 12 |
| Optimizer | Adam | Adam |
| Weight Decay | 0.0001 | 0.0001 |

## 3. Custom CNN Training Analysis

### 3.1 Model Architecture

A custom CNN was developed and trained from scratch.

The architecture consists of four convolutional blocks with increasing channel dimensions:

- 32 channels
- 64 channels
- 128 channels
- 256 channels

Each convolutional block includes convolution, batch normalization, ReLU activation, and max pooling.

The feature extraction layers are followed by adaptive average pooling, dropout, and a fully connected classification layer with four output classes.

### 3.2 Training Results

The Custom CNN was trained for 15 epochs.

| Metric | Result |
|---|---:|
| Total Epochs | 15 |
| Best Validation Loss | 0.3624 |
| Best Validation Loss Epoch | 15 |
| Training Accuracy | 86.92% |
| Validation Accuracy | 86.96% |

The model achieved a validation accuracy of 86.96% at the end of training. Its training accuracy was 86.92%, indicating similar performance on the training and validation datasets at the reported final epoch.

The lowest validation loss was 0.3624 at epoch 15.

### 3.3 Training Curve

The training and validation loss curves were recorded throughout the training process.

![Custom CNN Training Loss](../outputs/figures/cnn_training_history.png)

The training history provides a visual overview of the model's optimization process and the changes in training and validation loss across epochs.

## 4. ResNet18 Transfer Learning Analysis

### 4.1 Transfer Learning Strategy

ResNet18, a pretrained convolutional neural network, was used to explore transfer learning for brain tumor MRI classification.

The pretrained feature extraction layers were frozen, and the original fully connected classification layer was replaced with a new layer containing four output classes.

Only the final fully connected layer was trained during this experiment. The pretrained feature extraction layers were not fine-tuned.

This approach allowed the model to reuse pretrained image features while adapting the classification layer to the MRI dataset.

### 4.2 Training Results

ResNet18 was trained for 12 epochs.

| Metric | Result |
|---|---:|
| Total Epochs | 12 |
| Best Validation Loss | 0.4753 |
| Best Validation Loss Epoch | 12 |
| Training Accuracy | 84.51% |
| Validation Accuracy | 84.64% |

The model achieved a validation accuracy of 84.64%, with a training accuracy of 84.51%.

The lowest validation loss was 0.4753 at epoch 12.

### 4.3 Training Curve

The training and validation loss curves were recorded during the transfer learning process.

![ResNet18 Training History](../outputs/figures/resnet18_training_history.png)

These curves help illustrate the optimization behavior of the classification layer during training.

## 5. Training Performance Comparison

The following table summarizes the training and validation results of both models.

| Metric | Custom CNN | ResNet18 |
|---|---:|---:|
| Training Epochs | 15 | 12 |
| Training Accuracy | 86.92% | 84.51% |
| Validation Accuracy | 86.96% | 84.64% |
| Best Validation Loss | 0.3624 | 0.4753 |

Based on the recorded validation results, the Custom CNN achieved higher validation accuracy and lower validation loss than ResNet18.

The difference in validation accuracy was 2.32 percentage points.

These results suggest that the custom architecture performed better on this particular validation dataset under the selected training configurations.

However, the comparison should be interpreted carefully because the two models used different learning rates, training durations, and model architectures.

## 6. Discussion

Several observations can be made from the training experiments.

**1. Custom CNN achieved stronger validation performance.**

The Custom CNN achieved 86.96% validation accuracy, compared with 84.64% for ResNet18. It also recorded a lower best validation loss.

**2. Transfer learning did not outperform the custom model in this experiment.**

Although ResNet18 used pretrained ImageNet weights, its validation performance was lower than that of the custom CNN. One possible direction for further investigation is to unfreeze selected ResNet18 layers and evaluate whether fine-tuning improves performance.

**3. Training and validation accuracy were similar for both models.**

The small differences between training and validation accuracy indicate that the reported final training and validation accuracies were close. However, these values alone are not sufficient to establish whether a model is overfitting or generalizing well. A more complete assessment should consider the full training curves and independent test results.

**4. Training configuration may influence the comparison.**

The models were trained using different learning rates and numbers of epochs. Future experiments could use a more systematic hyperparameter search and consistent training protocols to investigate the effects of these choices.

## 7. Limitations

Several limitations should be considered:

- Only two model configurations were evaluated.
- ResNet18 used a frozen feature extractor; full-network fine-tuning was not performed.
- Hyperparameters were not exhaustively optimized.
- Training and validation performance do not establish clinical diagnostic reliability.
- Patient-level independence of the images was not independently verified, so potential patient-level data leakage cannot be ruled out.
- The dataset may not represent the diversity of MRI images encountered in different hospitals or clinical settings.

## 8. Future Improvements

Potential future experiments include:

- Fine-tuning selected ResNet18 convolutional layers.
- Exploring other pretrained architectures, such as EfficientNet and DenseNet.
- Applying systematic hyperparameter tuning.
- Evaluating additional data augmentation strategies.
- Investigating class-specific errors and model interpretability using Grad-CAM.
- Verifying patient-level separation where patient identifiers are available.
- Evaluating model robustness using independent datasets from different sources.

## 9. Conclusion

Two deep learning approaches were implemented and trained for four-class brain tumor MRI classification using PyTorch.

The Custom CNN achieved 86.96% validation accuracy and a best validation loss of 0.3624. ResNet18, using a frozen pretrained feature extractor and a newly trained classification layer, achieved 84.64% validation accuracy and a best validation loss of 0.4753.

Based on the current training experiments, the Custom CNN demonstrated better validation performance than the ResNet18 transfer learning configuration.

The experiments provided practical experience in CNN architecture development, transfer learning, model training, validation monitoring, and performance comparison using PyTorch.

Final performance on the independent testing dataset is documented separately in [`model_evaluation_report.md`](model_evaluation_report.md).

## 10. Tools and Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab
- Git and GitHub

## 11. Related Files

- [`01_data_exploration_and_preprocessing.ipynb`](../notebooks/01_data_exploration_and_preprocessing.ipynb)
- [`02_cnn_model_training.ipynb`](../notebooks/02_cnn_model_training.ipynb)
- [`03_resnet18_transfer_learning.ipynb`](../notebooks/03_resnet18_transfer_learning.ipynb)
- [`04_model_evaluation.ipynb`](../notebooks/04_model_evaluation.ipynb)
- [`model_evaluation_report.md`](model_evaluation_report.md)
- [`exploratory_data_analysis.md`](exploratory_data_analysis.md)
