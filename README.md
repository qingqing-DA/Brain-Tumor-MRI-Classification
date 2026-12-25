# Brain Tumor MRI Classification Using Deep Learning

**A Deep Learning Project Using PyTorch to Classify Brain MRI Images into Four Categories**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Model%20Evaluation-orange)
![Status](https://img.shields.io/badge/Project-Completed-success)

## 1. Project Overview

This project explores the application of deep learning techniques to brain MRI image classification.

Using Python and PyTorch, I developed and compared two image classification models:

- **Custom Convolutional Neural Network (CNN)**
- **ResNet18 with Transfer Learning**

The objective was to classify brain MRI images into four categories: Glioma, Meningioma, No Tumor, and Pituitary.

The project covers the complete machine learning workflow, including data exploration, image preprocessing, model development, training, validation, and independent testing.

## 2. Project Objectives

- Explore and analyze the structure and distribution of MRI image data.
- Perform image preprocessing and data augmentation.
- Build a custom CNN architecture using PyTorch.
- Apply transfer learning using pretrained ResNet18.
- Compare model performance using classification metrics.
- Analyze classification errors and identify opportunities for improvement.

## 3. Dataset Description

The dataset contains 7,200 MRI images across four categories.

| Category | Training | Testing | Total |
|---|---:|---:|---:|
| Glioma | 1,400 | 400 | 1,800 |
| Meningioma | 1,400 | 400 | 1,800 |
| No Tumor | 1,400 | 400 | 1,800 |
| Pituitary | 1,400 | 400 | 1,800 |
| **Total** | **5,600** | **1,600** | **7,200** |

The original training set was divided into training and validation subsets using stratified sampling.

- Training: 4,480 images
- Validation: 1,120 images
- Testing: 1,600 images

The independent testing set was reserved for final model evaluation.

## 4. Methodology

### Step 1: Data Exploration and Preprocessing

- Examined dataset structure and class distribution.
- Inspected image dimensions and image quality.
- Resized images to 224 × 224 pixels.
- Converted images into PyTorch tensors.
- Applied ImageNet normalization.
- Used random horizontal flipping and random rotation for training augmentation.
- Created stratified training and validation subsets.

### Step 2: Model Development

**Custom CNN**

Developed a CNN from scratch with four convolutional blocks, batch normalization, ReLU activation, max pooling, adaptive average pooling, and dropout.

**ResNet18 Transfer Learning**

Used pretrained ResNet18 as a feature extractor. Replaced the original classification layer with a four-class output layer and froze the pretrained feature extraction layers during training.

### Step 3: Model Evaluation

Evaluated both models on the independent testing dataset using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## 5. Experimental Results

### Overall Test Performance

| Metric | Custom CNN | ResNet18 |
|---|---:|---:|
| Accuracy | **81.75%** | 79.50% |
| Macro Precision | **82.32%** | 79.54% |
| Macro Recall | **81.75%** | 79.50% |
| Macro F1-score | **81.58%** | 78.76% |

The Custom CNN achieved higher overall test performance than the ResNet18 configuration in this experiment.

### Class-Level Recall

| Category | Custom CNN | ResNet18 |
|---|---:|---:|
| Glioma | 70.25% | 68.00% |
| Meningioma | 76.75% | 59.00% |
| No Tumor | 99.25% | 98.25% |
| Pituitary | 80.75% | **92.75%** |

The class-level results show that model performance varied across categories. ResNet18 achieved higher recall for Pituitary, while the Custom CNN performed better for Glioma and Meningioma.

### Model Performance Comparison

<img width="2670" height="1586" alt="model_comparison" src="https://github.com/user-attachments/assets/71c8c577-61d9-4b8f-bf80-22d61457195c" />

### Training Performance

<img width="2520" height="1525" alt="cnn_training_loss" src="https://github.com/user-attachments/assets/e1ecdefa-1178-45ba-a919-28fb1982ed8e" />

### Confusion Matrix

<img width="2196" height="1869" alt="resnet18_confusion_matrix" src="https://github.com/user-attachments/assets/78072c8f-d340-48db-8a6b-edccabc15e91" />

## 6. Key Findings

- The Custom CNN achieved 81.75% test accuracy, outperforming the frozen-feature-extractor ResNet18 configuration.
- Both models achieved high recall for the No Tumor category.
- Meningioma classification was more challenging for ResNet18.
- ResNet18 achieved higher recall for Pituitary.
- Class-level metrics and confusion matrices provided additional insights beyond overall accuracy.

## 7. Technologies and Tools

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch, CNN, ResNet18 |
| Data Processing | NumPy, Pandas |
| Data Visualization | Matplotlib, Seaborn |
| Model Evaluation | Scikit-learn |
| Development Environment | Google Colab, Jupyter Notebook |
| Version Control | Git, GitHub |

## 8. Project Structure

```text
Brain-Tumor-MRI-Classification/
│
├── data/
│   ├── raw/
│   └── processed/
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
│   ├── project_overview.md
│   ├── exploratory_data_analysis.md
│   ├── model_training_analysis.md
│   ├── model_evaluation_report.md
│   └── final_project_report.md
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 9. Detailed Reports

For more details about the experiments and analysis, see:

- [Project Overview](reports/project_overview.md)
- [Exploratory Data Analysis](reports/exploratory_data_analysis.md)
- [Model Training Analysis](reports/model_training_analysis.md)
- [Model Evaluation Report](reports/model_evaluation_report.md)
- [Final Project Report](reports/final_project_report.md)

## 10. Limitations and Future Work

This project is an experimental image classification study and is not intended for clinical diagnosis.

Potential improvements include:

- Fine-tuning pretrained ResNet18 layers.
- Exploring EfficientNet and DenseNet architectures.
- Applying Grad-CAM for model interpretability.
- Conducting systematic hyperparameter optimization.
- Evaluating model generalization on external datasets.
- Verifying patient-level data separation where patient identifiers are available.

## 11. Author

**Na Ren**

M.S. in Computer Science

Interested in Data Analysis, Machine Learning, Deep Learning, and Research Support.

GitHub: [Your GitHub Profile URL]
