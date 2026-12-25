# Brain Tumor MRI Classification Using Deep Learning

## 1. Introduction

Brain tumor classification using Magnetic Resonance Imaging (MRI) is an important application of medical image analysis and deep learning. Convolutional Neural Networks (CNNs) can automatically extract visual features from medical images and learn patterns associated with different image categories.

This project develops and evaluates a deep learning-based image classification pipeline using PyTorch. Two models, a custom Convolutional Neural Network (CNN) and a pretrained ResNet18 model, are trained and compared to investigate their classification performance on a four-class brain MRI dataset.

The project covers the complete machine learning workflow, including data exploration, preprocessing, model development, training, evaluation, and performance comparison.

## 2. Research Objectives

The main objectives are:

- Explore and analyze a brain MRI image dataset containing four categories.
- Perform image preprocessing and prepare training, validation, and testing datasets.
- Develop a custom CNN model for multi-class image classification.
- Apply transfer learning using an ImageNet-pretrained ResNet18 model.
- Evaluate both models using independent test data.
- Compare model performance using accuracy, precision, recall, F1-score, and confusion matrices.
- Identify classification strengths, weaknesses, and opportunities for further improvement.

## 3. Dataset Description

The dataset contains 7,200 brain MRI images organized into four categories.

| Class | Training Images | Testing Images | Total |
|---|---:|---:|---:|
| Glioma | 1,400 | 400 | 1,800 |
| Meningioma | 1,400 | 400 | 1,800 |
| No Tumor | 1,400 | 400 | 1,800 |
| Pituitary | 1,400 | 400 | 1,800 |
| **Total** | **5,600** | **1,600** | **7,200** |

The original Training folder was further divided into training and validation subsets using stratified sampling.

### Dataset Split

| Dataset | Number of Images | Percentage |
|---|---:|---:|
| Training | 4,480 | 62.22% |
| Validation | 1,120 | 15.56% |
| Testing | 1,600 | 22.22% |
| **Total** | **7,200** | **100%** |

The training and validation split used an 80/20 ratio with random seed 42. Stratified sampling maintained the same class distribution across subsets.

The independent Testing folder was reserved for final model evaluation and was not used during model training or validation-based model selection.

## 4. Exploratory Data Analysis and Preprocessing

### 4.1 Data Exploration

The initial analysis examined:

- Image counts across the four categories.
- Image dimensions and file formats.
- Image metadata and basic integrity.
- Sample MRI images from each category.
- Class distribution and potential dataset imbalance.

All four categories contain an equal number of images, resulting in a balanced dataset.

### 4.2 Image Preprocessing

The following preprocessing steps were applied:

1. Resized images to 224 × 224 pixels.
2. Converted images into PyTorch tensors.
3. Normalized image channels using ImageNet mean and standard deviation.
4. Applied random horizontal flipping and random rotation of up to 10 degrees to training images.
5. Used deterministic preprocessing for validation and testing images.

Data augmentation was applied only to training data to introduce variation and potentially improve model generalization.

## 5. Model Development

Two deep learning approaches were implemented using PyTorch.

### 5.1 Custom Convolutional Neural Network

A custom CNN architecture was developed to learn image features directly from the MRI dataset.

The architecture includes:

- Four convolutional blocks.
- Convolutional layers with 32, 64, 128, and 256 filters.
- Batch Normalization.
- ReLU activation functions.
- Max Pooling layers.
- Adaptive Average Pooling.
- Dropout for regularization.
- A fully connected classification layer with four output classes.

The model was trained using:

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Learning Rate | 0.001 |
| Weight Decay | 0.0001 |
| Batch Size | 32 |
| Training Epochs | 15 |
| Random Seed | 42 |

The best checkpoint was selected based on the lowest validation loss.

### 5.2 ResNet18 Transfer Learning

ResNet18 was implemented using ImageNet-pretrained weights.

The transfer learning approach included:

1. Loading the pretrained ResNet18 architecture.
2. Freezing the pretrained feature extraction layers.
3. Replacing the final fully connected layer with a four-class classifier.
4. Training the new classification layer using the brain MRI training dataset.

The model configuration was:

| Parameter | Value |
|---|---|
| Architecture | ResNet18 |
| Pretrained Weights | ImageNet |
| Training Strategy | Frozen Feature Extractor |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Learning Rate | 0.0001 |
| Weight Decay | 0.0001 |
| Batch Size | 32 |
| Training Epochs | 12 |
| Random Seed | 42 |

The best model checkpoint was selected according to validation loss.

## 6. Experimental Results

Both models were evaluated on the independent testing dataset containing 1,600 MRI images.

### 6.1 Overall Model Performance

| Evaluation Metric | Custom CNN | ResNet18 |
|---|---:|---:|
| Accuracy | **81.75%** | 79.50% |
| Precision (Macro) | **82.32%** | 79.54% |
| Recall (Macro) | **81.75%** | 79.50% |
| F1-score (Macro) | **81.58%** | 78.76% |
| F1-score (Weighted) | **81.58%** | 78.76% |

The custom CNN achieved higher overall test accuracy and macro F1-score than the frozen-feature-extractor ResNet18 model.

### 6.2 Class-Level Performance

The following table presents the recall scores for each category.

| Class | Custom CNN Recall | ResNet18 Recall |
|---|---:|---:|
| Glioma | 70.25% | 68.00% |
| Meningioma | 76.75% | 59.00% |
| No Tumor | 99.25% | 98.25% |
| Pituitary | 80.75% | 92.75% |

Key observations:

- Both models achieved high recall for the No Tumor category.
- The custom CNN performed better on Meningioma classification.
- ResNet18 achieved higher recall for Pituitary classification.
- Glioma classification remains an area for improvement for both models.

### 6.3 Training Performance

The custom CNN achieved a best validation loss of 0.3624 at epoch 15, with validation accuracy of approximately 86.96%.

ResNet18 achieved a best validation loss of 0.4753 at epoch 12, with validation accuracy of approximately 84.64%.

The CNN validation loss showed noticeable fluctuations during training, while ResNet18 demonstrated a more gradual decrease in validation loss.

These results indicate differences in training behavior between the two architectures.

## 7. Discussion

The experimental results show that the custom CNN outperformed the frozen-feature-extractor ResNet18 model on the independent test dataset.

Although ResNet18 uses pretrained ImageNet features, transfer learning does not necessarily guarantee better performance on every domain-specific dataset.

Several factors may have contributed to the observed results:

- The custom CNN learned features directly from the target MRI dataset.
- The ResNet18 feature extraction layers remained frozen, limiting domain-specific feature adaptation.
- Differences in model capacity and training configuration may have influenced generalization.
- Class-specific visual characteristics may affect the performance of different architectures.

The class-level results also show that overall accuracy alone does not fully describe model behavior. For example, ResNet18 achieved higher Pituitary recall, while the custom CNN performed better on Meningioma recall.

Therefore, evaluating multiple metrics and examining confusion matrices are important for understanding classification performance.

## 8. Limitations

Several limitations should be considered:

1. **Limited model selection:** Only two model configurations were evaluated.
2. **Frozen feature extraction:** ResNet18 was trained with frozen feature extraction layers rather than full fine-tuning.
3. **Data augmentation:** The suitability of horizontal flipping and rotation for medical imaging should be further investigated.
4. **Dataset generalization:** The evaluation was performed on the supplied dataset. Performance on images from other hospitals, scanners, or populations has not been established.
5. **Class-specific errors:** Both models showed weaker recall for some categories, particularly Glioma.
6. **Clinical validation:** This project is an educational and research-oriented image classification experiment, not a clinically validated diagnostic system.

## 9. Future Work

Potential improvements include:

- Fine-tuning selected ResNet18 layers to improve domain adaptation.
- Experimenting with alternative architectures such as EfficientNet and DenseNet.
- Conducting systematic hyperparameter optimization.
- Evaluating additional data augmentation strategies suitable for MRI images.
- Performing error analysis on misclassified images.
- Exploring explainability methods such as Grad-CAM to visualize model attention.
- Evaluating models on external datasets to investigate generalization.

## 10. Conclusion

This project implemented a complete deep learning workflow for four-class brain MRI image classification using PyTorch.

A custom CNN and an ImageNet-pretrained ResNet18 model were developed and evaluated using an independent testing dataset.

The custom CNN achieved 81.75% test accuracy and an 81.58% macro F1-score, outperforming the frozen-feature-extractor ResNet18 model, which achieved 79.50% test accuracy and a 78.76% macro F1-score.

The experiment demonstrates the application of data exploration, image preprocessing, deep learning, transfer learning, model evaluation, and comparative analysis.

It also highlights the importance of examining class-level performance and model limitations rather than relying solely on overall accuracy.

## 11. Tools and Technologies

- **Programming Language:** Python
- **Deep Learning Framework:** PyTorch
- **Model Architectures:** Custom CNN, ResNet18
- **Data Processing:** NumPy, Pandas
- **Machine Learning Evaluation:** Scikit-learn
- **Data Visualization:** Matplotlib
- **Development Environment:** Google Colab
- **Version Control:** Git and GitHub

## 12. Project Structure

```text
Brain-Tumor-MRI-Classification/
│
├── data/
│
├── notebooks/
│   ├── 01_data_exploration_and_preprocessing.ipynb
│   ├── 02_cnn_model_training.ipynb
│   ├── 03_resnet18_transfer_learning.ipynb
│   └── 04_model_evaluation.ipynb
│
├── src/
│
├── outputs/
│   ├── figures/
│   └── model_results/
│
├── reports/
│   └── final_project_report.md
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 13. References

- PyTorch Documentation: https://pytorch.org/docs/stable/index.html
- Torchvision Models Documentation: https://pytorch.org/vision/stable/models/resnet.html
- Scikit-learn Documentation: https://scikit-learn.org/stable/
- Matplotlib Documentation: https://matplotlib.org/stable/

**Dataset Reference:** Add the original dataset title, source URL, and attribution/license information here before publishing the repository.
