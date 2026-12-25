# Exploratory Data Analysis (EDA)
## Brain Tumor MRI Classification Using Deep Learning

## 1. Introduction

Exploratory Data Analysis (EDA) was conducted to understand the structure, distribution, and characteristics of the brain MRI image dataset before developing deep learning models.

The purpose of this analysis was to:

- Examine the dataset structure and organization.
- Analyze the distribution of images across four categories.
- Inspect image dimensions, formats, and metadata.
- Check image data integrity.
- Prepare the dataset for deep learning model development.
- Create training, validation, and testing subsets while maintaining class balance.

The analysis was performed using Python and common data analysis and visualization libraries.

## 2. Dataset Overview

The dataset consists of brain MRI images organized into four categories:

1. Glioma
2. Meningioma
3. No Tumor
4. Pituitary

The original dataset contains two main directories:

- `Training/`
- `Testing/`

The Training directory was used to create training and validation subsets. The Testing directory was reserved for final model evaluation.

### 2.1 Dataset Structure

```text
data/
└── raw/
    ├── Training/
    │   ├── glioma/
    │   ├── meningioma/
    │   ├── notumor/
    │   └── pituitary/
    │
    └── Testing/
        ├── glioma/
        ├── meningioma/
        ├── notumor/
        └── pituitary/
```

### 2.2 Dataset Statistics

The dataset contains 7,200 images in total.

| Class | Training Images | Testing Images | Total |
|---|---:|---:|---:|
| Glioma | 1,400 | 400 | 1,800 |
| Meningioma | 1,400 | 400 | 1,800 |
| No Tumor | 1,400 | 400 | 1,800 |
| Pituitary | 1,400 | 400 | 1,800 |
| **Total** | **5,600** | **1,600** | **7,200** |

Each category accounts for 25% of the entire dataset.

### 2.3 Class Distribution

The class distribution analysis indicates that all four categories contain an equal number of images.

This balanced distribution reduces the risk of one category dominating the model training process due to a substantially larger sample size.

![Dataset Class Distribution](../outputs/figures/class_distribution.png)

**Key Findings:**

- The dataset contains four equally represented categories.
- Each category has 1,800 images.
- No class imbalance was observed in the original dataset counts.
- Each category contains 1,400 training images and 400 testing images.

## 3. Image Metadata and Data Quality Assessment

Image metadata was examined to understand the technical characteristics of the dataset.

The metadata analysis included:

- Image dimensions.
- Image file formats.
- Image color modes.
- Basic image readability and integrity checks.

The results were recorded in:

`outputs/model_results/image_metadata.csv`

This file provides image-level information that can support further quality assessment and data preprocessing.

### 3.1 Data Quality Checks

The initial data inspection was designed to identify potential issues such as:

- Unreadable image files.
- Unexpected image formats.
- Inconsistent image dimensions.
- Missing or incorrectly organized class folders.

These checks help ensure that images can be loaded consistently before model training.

**Note:** Dataset-level quality checks do not establish that MRI images are clinically appropriate or free from acquisition-related artifacts.

## 4. Image Visualization

Representative MRI images from the four categories were inspected to understand the visual characteristics of the dataset.

Visual inspection is useful for identifying:

- Differences in image appearance across categories.
- Variation in image dimensions and intensity.
- Potential visual artifacts.
- Differences in image orientation and composition.

Sample images were displayed during the data exploration process.

This step provided an initial understanding of the image data before applying preprocessing and deep learning methods.

## 5. Data Preprocessing

Before model training, all images were transformed into a consistent format.

### 5.1 Image Resizing

All images were resized to:

**224 × 224 pixels**

Consistent image dimensions allow images to be processed in batches by the neural network.

### 5.2 Tensor Conversion

Images were converted into PyTorch tensors to support GPU-compatible deep learning operations.

### 5.3 Image Normalization

Image channels were normalized using the ImageNet mean and standard deviation:

| Channel | Mean | Standard Deviation |
|---|---:|---:|
| Red | 0.485 | 0.229 |
| Green | 0.456 | 0.224 |
| Blue | 0.406 | 0.225 |

Normalization was applied consistently to training, validation, and testing images.

### 5.4 Data Augmentation

To introduce variation into the training data, the following transformations were applied:

- Random horizontal flipping with probability 0.5.
- Random rotation within ±10 degrees.

Data augmentation was applied only to the training subset.

Validation and testing images used deterministic preprocessing without random augmentation.

Because MRI orientation and anatomical features can be important, the suitability of these transformations should be further assessed in future experiments.

## 6. Training, Validation, and Testing Split

The original Training directory contained 5,600 images.

It was divided into training and validation subsets using stratified sampling.

The split configuration was:

- Training ratio: 80%
- Validation ratio: 20%
- Random seed: 42

The original Testing directory was kept separate for final evaluation.

### 6.1 Final Dataset Split

| Class | Training | Validation | Testing |
|---|---:|---:|---:|
| Glioma | 1,120 | 280 | 400 |
| Meningioma | 1,120 | 280 | 400 |
| No Tumor | 1,120 | 280 | 400 |
| Pituitary | 1,120 | 280 | 400 |
| **Total** | **4,480** | **1,120** | **1,600** |

### 6.2 Split Rationale

Stratified sampling was used to preserve the original class proportions across training and validation subsets.

This helps ensure that each subset contains an equal representation of the four categories.

The independent Testing directory was not used during model training or validation-based model selection.

The resulting dataset distribution was:

- Training: 62.22% of the complete dataset.
- Validation: 15.56% of the complete dataset.
- Testing: 22.22% of the complete dataset.

## 7. Data Loading and Preparation

PyTorch `ImageFolder` was used to load images from the class-specific directories.

`DataLoader` was used to create batches for model training and evaluation.

The main configuration was:

| Parameter | Value |
|---|---|
| Image Size | 224 × 224 |
| Batch Size | 32 |
| Number of Classes | 4 |
| Random Seed | 42 |
| Training Samples | 4,480 |
| Validation Samples | 1,120 |
| Testing Samples | 1,600 |

The class labels were automatically mapped to numerical indices through `ImageFolder`.

The same class ordering was used in subsequent model training and evaluation.

## 8. EDA Findings and Interpretation

The exploratory analysis produced several important observations:

1. **Balanced class distribution:** Each category contains the same number of images, providing a balanced dataset for multi-class classification.

2. **Consistent dataset organization:** Images are organized into separate category folders, supporting automated loading through PyTorch.

3. **Preprocessing consistency:** Resizing and normalization provide consistent image inputs for model development.

4. **Training augmentation:** Random transformations introduce additional variation into training images.

5. **Independent evaluation:** The original Testing directory remains separate from training and validation, supporting an independent final evaluation.

These findings provided the foundation for the subsequent CNN and ResNet18 experiments.

## 9. Limitations and Considerations

Several considerations remain important:

- Equal class counts do not guarantee equal image quality or visual complexity.
- Image-level metadata checks do not replace expert medical image review.
- The suitability of augmentation techniques should be investigated further.
- The dataset's external representativeness has not been established.
- Patient-level independence cannot be confirmed from folder-level image counts alone.

In particular, if multiple images originate from the same patient, patient-level splitting would be important to reduce potential data leakage.

## 10. Conclusion

The exploratory data analysis established a structured understanding of the brain MRI dataset before deep learning model development.

The analysis confirmed that the dataset contains 7,200 images across four equally represented categories.

Image metadata inspection, data quality checks, image resizing, normalization, and stratified dataset splitting were completed to prepare the data for subsequent model training.

The resulting datasets were used in the development and evaluation of a custom CNN and a pretrained ResNet18 model.

This stage demonstrates the importance of systematic data exploration and preprocessing in building reproducible machine learning experiments.

## 11. Tools and Technologies

- Python
- Pandas
- NumPy
- PyTorch
- Torchvision
- Scikit-learn
- Matplotlib
- Seaborn
- Google Colab

## 12. Related Project Files

### Notebook

`notebooks/01_data_exploration_and_preprocessing.ipynb`

### Dataset Analysis Outputs

```text
outputs/
└── model_results/
    ├── dataset_summary.csv
    ├── dataset_config.json
    ├── train_validation_test_split.csv
    └── image_metadata.csv
```

### Visualization

```text
outputs/
└── figures/
    └── class_distribution.png
```

**Dataset Reference:** Add the original dataset title, source URL, and attribution/license information before publishing the repository.
