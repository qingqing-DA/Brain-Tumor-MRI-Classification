# Project Overview

## 1. Project Title

**Brain Tumor MRI Classification Using Deep Learning and PyTorch**

## 2. Project Background

Brain tumor classification using magnetic resonance imaging (MRI) is an important application of medical image analysis and deep learning.

Deep learning models, particularly Convolutional Neural Networks (CNNs), can automatically learn visual features from medical images and identify patterns associated with different image categories.

This project explores how deep learning techniques can be applied to classify brain MRI images into four categories: Glioma, Meningioma, No Tumor, and Pituitary.

The project focuses on developing, training, and evaluating image classification models using PyTorch, with an emphasis on experimental comparison and data-driven analysis.

## 3. Project Objectives

The main objectives are:

- Explore and understand the structure and distribution of a brain MRI image dataset.
- Perform image preprocessing and data augmentation.
- Develop a custom CNN model for multi-class image classification.
- Apply transfer learning using a pretrained ResNet18 architecture.
- Train and validate both models using PyTorch.
- Compare model performance using classification metrics and confusion matrices.
- Analyze model strengths, weaknesses, and potential improvements.

## 4. Research Questions

This project investigates the following questions:

1. Can a custom CNN effectively classify brain MRI images into four categories?
2. How does a pretrained ResNet18 model perform compared with a custom CNN?
3. Which tumor categories are more challenging for the models to classify?
4. What insights can be obtained from training curves, classification reports, and confusion matrices?
5. How can model architecture and training strategies be improved in future experiments?

## 5. Dataset Description

The dataset contains 7,200 brain MRI images distributed across four categories.

| Category | Training | Testing | Total |
|---|---:|---:|---:|
| Glioma | 1,400 | 400 | 1,800 |
| Meningioma | 1,400 | 400 | 1,800 |
| No Tumor | 1,400 | 400 | 1,800 |
| Pituitary | 1,400 | 400 | 1,800 |
| **Total** | **5,600** | **1,600** | **7,200** |

The original training data was further divided into training and validation subsets using stratified sampling.

| Subset | Number of Images |
|---|---:|
| Training | 4,480 |
| Validation | 1,120 |
| Testing | 1,600 |
| **Total** | **7,200** |

The independent testing subset was reserved for final model evaluation.

## 6. Methodology

The project follows a structured machine learning workflow.

### Step 1: Data Exploration

- Examine dataset organization and image distribution.
- Analyze the number of images in each category.
- Inspect image dimensions and basic image properties.
- Check image files for readability.
- Visualize representative MRI images.

### Step 2: Image Preprocessing

- Resize images to 224 × 224 pixels.
- Convert images into PyTorch tensors.
- Normalize image channels using ImageNet mean and standard deviation.
- Apply data augmentation to the training set, including random horizontal flipping and random rotation.
- Use stratified sampling to create training and validation subsets.

### Step 3: Model Development

Two deep learning approaches were implemented.

**Model 1: Custom CNN**

A CNN architecture was developed from scratch with four convolutional blocks, batch normalization, ReLU activation, max pooling, adaptive average pooling, and dropout.

**Model 2: ResNet18 Transfer Learning**

A pretrained ResNet18 model was used as a feature extractor. Its original classification layer was replaced with a four-class fully connected layer. The feature extraction layers were frozen during training.

### Step 4: Model Training

Both models were trained using:

- PyTorch
- Adam optimizer
- Cross-Entropy Loss
- Batch size of 32
- Weight decay of 0.0001

Training and validation loss and accuracy were recorded to monitor model performance.

### Step 5: Model Evaluation

The trained models were evaluated using the independent testing dataset.

Evaluation metrics included:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

The results were compared at both overall and class-specific levels.

## 7. Experimental Results

### 7.1 Training and Validation Performance

| Metric | Custom CNN | ResNet18 |
|---|---:|---:|
| Training Accuracy | 86.92% | 84.51% |
| Validation Accuracy | 86.96% | 84.64% |
| Best Validation Loss | 0.3624 | 0.4753 |
| Training Epochs | 15 | 12 |

The Custom CNN achieved higher validation accuracy and lower validation loss than the ResNet18 configuration in these experiments.

### 7.2 Independent Test Performance

| Metric | Custom CNN | ResNet18 |
|---|---:|---:|
| Accuracy | 81.75% | 79.50% |
| Macro Precision | 82.32% | 79.54% |
| Macro Recall | 81.75% | 79.50% |
| Macro F1-score | 81.58% | 78.76% |

The Custom CNN achieved higher overall test performance than ResNet18 on the independent test subset.

### 7.3 Class-Level Recall

| Category | Custom CNN | ResNet18 |
|---|---:|---:|
| Glioma | 70.25% | 68.00% |
| Meningioma | 76.75% | 59.00% |
| No Tumor | 99.25% | 98.25% |
| Pituitary | 80.75% | 92.75% |

Both models achieved high recall for the No Tumor category.

ResNet18 performed better on the Pituitary category, while the Custom CNN achieved higher recall on Glioma and Meningioma.

These class-level differences demonstrate why evaluating only overall accuracy may not provide a complete understanding of model performance.

## 8. Key Findings

The experiments produced several findings:

1. The Custom CNN achieved better overall validation and test performance than the frozen-feature-extractor ResNet18 configuration.
2. Both models performed particularly well on the No Tumor category.
3. Meningioma classification was more challenging for ResNet18 than for the Custom CNN.
4. ResNet18 achieved higher recall for Pituitary images.
5. Class-level evaluation provided additional insights that were not visible from overall accuracy alone.

These findings are specific to the dataset and experimental configurations used in this project. They should not be interpreted as evidence of clinical diagnostic performance.

## 9. Project Limitations

- The experiments used a single MRI image dataset.
- Only two model configurations were compared.
- ResNet18 feature extraction layers were frozen; full fine-tuning was not investigated.
- Patient-level independence was not independently verified.
- External validation using images from different institutions was not performed.
- The models are experimental classification systems and are not intended for clinical diagnosis.

## 10. Future Work

Potential directions for further research include:

- Fine-tuning pretrained ResNet18 layers.
- Comparing additional architectures such as EfficientNet and DenseNet.
- Exploring hyperparameter optimization.
- Applying Grad-CAM for model interpretability.
- Investigating class-specific misclassification patterns.
- Testing model generalization on independent datasets.
- Verifying patient-level separation to reduce potential data leakage.

## 11. Technical Skills Demonstrated

| Area | Technologies and Skills |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch, CNN, Transfer Learning, ResNet18 |
| Data Processing | NumPy, Pandas, Image Preprocessing |
| Data Visualization | Matplotlib, Seaborn |
| Model Evaluation | Scikit-learn, Classification Report, Confusion Matrix |
| Development Environment | Google Colab, Jupyter Notebook |
| Version Control | Git, GitHub |

## 12. Project Structure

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

## 13. Conclusion

This project demonstrates an end-to-end deep learning workflow for brain MRI image classification, including data exploration, preprocessing, model development, training, validation, and independent testing.

By implementing and comparing a custom CNN with a pretrained ResNet18 model, the project provides practical experience in deep learning experimentation, transfer learning, performance evaluation, and analytical interpretation.

Beyond model development, the project emphasizes the importance of class-level evaluation, reproducibility, and critical analysis of experimental limitations.

The work demonstrates the application of Python, PyTorch, machine learning, and data analysis techniques to a biomedical image classification problem.
