# Brain-Tumor-MRI-Classification
Brain MRI Image Classification Using CNN and ResNet18 Transfer Learning with PyTorch
# Brain Tumor MRI Classification Using Deep Learning

**Deep Learning | PyTorch | Medical Image Classification | Computer Vision**
<img width="2670" height="1586" alt="model_comparison" src="https://github.com/user-attachments/assets/556ea07c-2834-4683-87f7-ab991a7a43c7" />


## 1. Project Overview

This project explores the application of deep learning techniques for brain MRI image classification.

Using Python and PyTorch, the project aims to develop and evaluate deep learning models to classify brain MRI images into four categories:

- Glioma
- Meningioma
- Pituitary Tumor
- No Tumor

Two deep learning approaches are investigated: a custom Convolutional Neural Network (CNN) and ResNet18 with transfer learning.

The project follows an end-to-end workflow, including image data exploration, preprocessing, model development, training, evaluation, and visualization.

**Project Status:** In Progress

## 2. Research Objectives

The main objectives are:

- Explore and preprocess brain MRI image datasets.
- Develop a CNN model for multi-class image classification.
- Apply transfer learning using a pretrained ResNet18 model.
- Implement image augmentation techniques to improve model generalization.
- Compare model performance using classification evaluation metrics.
- Analyze model predictions and classification errors.

## 3. Dataset Description

The project is designed to use a publicly available Brain Tumor MRI dataset from Kaggle.

The dataset contains four image categories:

| Class | Description |
|---|---|
| Glioma | MRI images associated with glioma |
| Meningioma | MRI images associated with meningioma |
| Pituitary | MRI images associated with pituitary tumors |
| No Tumor | MRI images without an identified tumor |

**Dataset Source:** [Kaggle – Brain Tumor MRI Dataset](https://www.kaggle.com/datasets)

The exact dataset link, image counts, and train/test split will be documented after the dataset is selected and inspected.

*Note: The dataset is intended for research and educational purposes. Model predictions are not intended for clinical diagnosis.*

## 4. Methodology

### 4.1 Data Exploration and Preprocessing

The following preprocessing steps are planned:

- Inspect image dimensions and image formats.
- Analyze the number of images in each class.
- Resize images to a consistent input size.
- Convert images into PyTorch tensors.
- Normalize image pixel values.
- Apply data augmentation to training images.
- Separate training, validation, and testing datasets.

### 4.2 Deep Learning Models

**Model 1: Custom Convolutional Neural Network (CNN)**

A custom CNN will be developed as a baseline classification model.

The architecture includes:

- Convolutional Layers
- ReLU Activation
- Max Pooling
- Fully Connected Layers
- Dropout
- Softmax-based class probability interpretation

**Model 2: ResNet18 Transfer Learning**

A pretrained ResNet18 model will be adapted for four-class brain MRI classification.

The approach includes:

- Loading pretrained ResNet18 weights.
- Replacing the final fully connected layer.
- Fine-tuning selected model parameters.
- Training and validating the adapted model.

### 4.3 Model Training

The training process will use:

- Loss Function: Cross-Entropy Loss
- Optimizer: Adam
- Learning Rate: To be determined experimentally
- Batch Size: To be determined
- Epochs: To be determined

Training and validation performance will be monitored throughout the training process.

## 5. Model Evaluation

The models will be evaluated using the following metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification performance |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of actual positive samples correctly identified |
| F1-score | Balance between precision and recall |
| Confusion Matrix | Analysis of correct and incorrect classifications |

Additional visualizations will include:

- Training and Validation Loss Curves
- Training and Validation Accuracy Curves
- Confusion Matrix
- Sample Prediction Results

Model comparison will be conducted using the same test dataset and evaluation criteria.

## 6. Project Structure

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
│   ├── __init__.py
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   └── visualization.py
│
├── outputs/
│   ├── figures/
│   └── model_results/
│
├── reports/
│   ├── executive_summary.md
│   ├── final_analysis_report.md
│   └── model_evaluation_report.md
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 7. Technologies and Libraries

| Category | Tools |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Computer Vision | Torchvision |
| Data Processing | NumPy, Pandas |
| Image Processing | Pillow |
| Data Visualization | Matplotlib, Seaborn |
| Model Evaluation | Scikit-learn |
| Development Environment | Jupyter Notebook |
| Version Control | Git, GitHub |

## 8. Installation and Usage

### Step 1: Clone the Repository

```bash
git clone https://github.com/qingqing-DA/Brain-Tumor-MRI-Classification.git

cd Brain-Tumor-MRI-Classification
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```bash
.venv\Scripts\activate
```

**macOS/Linux:**

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare the Dataset

Download the selected Brain Tumor MRI dataset from Kaggle.

Organize the dataset according to the directory structure described in the Dataset Description section and the data loading implementation.

### Step 5: Run the Notebooks

Open Jupyter Notebook:

```bash
jupyter notebook
```

Run the notebooks in the following order:

1. Data Exploration and Preprocessing
2. CNN Model Training
3. ResNet18 Transfer Learning
4. Model Evaluation

## 9. Expected Outputs

The project aims to generate the following results:

**Data Exploration**
- Class distribution visualization
- Sample MRI image visualization
- Image preprocessing examples

**Model Training**
- Training and validation loss curves
- Training and validation accuracy curves
- Trained model weights

**Model Evaluation**
- Classification report
- Confusion matrix
- Model performance comparison
- Sample prediction visualizations

Actual experimental results will be added after model training and evaluation.

## 10. Research Significance

This project provides practical experience in applying deep learning and computer vision techniques to medical image classification.

It demonstrates an analytical workflow involving image preprocessing, neural network development, transfer learning, model evaluation, and interpretation of classification results.

The project also explores how pretrained deep learning architectures can be adapted to specialized image classification tasks.

## 11. Future Improvements

Potential improvements include:

- Experimenting with additional CNN architectures.
- Exploring ResNet50 and EfficientNet.
- Applying learning rate scheduling and hyperparameter tuning.
- Addressing class imbalance where necessary.
- Exploring model interpretability techniques such as Grad-CAM.
- Evaluating model generalization on independent datasets.

## 12. Disclaimer

This project is intended for educational and research purposes only. It is not a medical device and should not be used to diagnose, treat, or make clinical decisions about brain tumors.

## 13. Author

**Na Ren**

Master of Science in Computer Science

Interests: Data Science | Deep Learning | Medical AI | Biomedical Data Analysis | Research Support

