# ID Card Image Quality Classifier

A deep learning-based image classification system that evaluates the visual quality of identity card images using **PyTorch** and **MobileNetV3-Small**.

The model classifies input images into four categories: `good`, `blur`, `low_light`, and `glare`. It is designed to identify common image quality issues that may affect document readability, rather than verifying the authenticity or validity of identity documents.

The project covers the end-to-end development workflow, including dataset preparation, image augmentation, transfer learning, model evaluation, quantization experiments, benchmarking, and API deployment using **FastAPI** and **Docker**.

## Problem Statement

In digital KYC (Know Your Customer) processes, users are often required to capture and upload images of their identity documents. However, the quality of these images can vary depending on camera conditions, lighting, and user handling.

Common image quality issues include:

- **Blur:** Text and visual details become difficult to read due to image blur.
- **Low Light:** Insufficient lighting reduces image visibility and detail.
- **Glare:** Reflections or excessive brightness obscure parts of the document.

These issues can potentially affect downstream document processing, including OCR and other computer vision tasks.

This project addresses the image quality assessment problem by developing a lightweight deep learning classifier that automatically categorizes identity document images into four quality classes: `good`, `blur`, `low_light`, and `glare`.

## Features

- **Four-Class Image Classification:** Classifies identity card images into `good`, `blur`, `low_light`, and `glare`.
- **Transfer Learning:** Uses pretrained MobileNetV3-Small as the backbone with a custom classification head.
- **Image Preprocessing:** Applies resizing with padding and ImageNet normalization to maintain consistent model input.
- **Model Evaluation:** Evaluates classification performance using accuracy, precision, recall, macro F1-score, and a confusion matrix.
- **Quantization Experiment:** Compares FP32 and INT8 model performance, including model size, inference latency, and classification metrics.
- **REST API:** Provides image classification through FastAPI endpoints.
- **Docker Deployment:** Packages the inference application and its dependencies into a Docker container.
- **Automated Testing:** Uses pytest to test preprocessing, model loading, and API endpoints.

## Model Architecture

This project uses **MobileNetV3-Small**, a lightweight convolutional neural network (CNN), as the backbone for image classification.

The model is initialized with pretrained ImageNet weights and adapted through transfer learning by replacing its original classification layer with a custom output layer for four classes.

### Architecture Overview

- **Backbone:** MobileNetV3-Small
- **Pretrained Weights:** ImageNet
- **Input Shape:** `3 × 224 × 224` (RGB)
- **Output Classes:** 4
- **Inference Device:** CPU

### Image Preprocessing

Before inference, each input image undergoes the following preprocessing steps:

1. Convert the image to RGB format.
2. Resize the image to fit within a `224 × 224` canvas while preserving its aspect ratio through padding.
3. Convert the image into a PyTorch tensor.
4. Normalize the tensor using ImageNet mean and standard deviation.

### Classification Pipeline

The inference pipeline follows this sequence:

`Input Image → Preprocessing → MobileNetV3-Small → Softmax → Predicted Class`

The model produces class scores, which are converted into probabilities using Softmax. The class with the highest probability is returned as the prediction, along with its confidence score.

### Inference Pipeline

The following diagram illustrates how an input image is processed before generating a classification result.

```mermaid
flowchart TD
    A[Input Image] --> B[RGB Conversion]
    B --> C[Resize with Padding<br/>224 × 224]
    C --> D[Tensor Conversion]
    D --> E[ImageNet Normalization]
    E --> F[MobileNetV3-Small<br/>Pretrained Backbone]
    F --> G[Custom Classifier]
    G --> H[Softmax]
    H --> I[Predicted Class<br/>+ Confidence]
```

## Project Structure

```text
kyc-document-quality-checker/
├── app/                          # FastAPI application for inference
│   ├── main.py                   # API routes and application setup
│   ├── model_loader.py           # Loads the trained model checkpoint
│   ├── preprocessing.py          # Image preprocessing used by the API
│   └── schemas.py                # Request and response schemas
├── benchmarks/                   # Benchmark outputs and related files
├── checkpoints/                  # Model checkpoints (not committed to Git)
├── dataset/                      # Raw and processed datasets (not committed)
│   ├── raw/
│   └── processed/
├── notebooks/                    # Exploratory notebooks
├── src/                          # Model development and experiment scripts
│   ├── data/
│   │   ├── audit_dataset.py       # Dataset checks
│   │   ├── augmentation.py       # Image quality augmentations
│   │   ├── build_dataset.py      # Builds train/validation/test datasets
│   │   ├── dataset.py            # PyTorch dataset implementation
│   │   ├── test_augmentation.py  # Augmentation checks
│   │   └── transforms.py         # Image transforms
│   ├── evaluation/
│   │   └── evaluate.py           # Model evaluation
│   ├── models/
│   │   └── model.py              # MobileNetV3-Small classifier
│   ├── quantization/
│   │   ├── __init__.py
│   │   ├── benchmark.py          # FP32/INT8 benchmarking
│   │   └── quantize.py           # Static INT8 quantization
│   └── training/
│       └── train.py              # Model training
├── tests/
│   ├── test_api.py               # API endpoint tests
│   ├── test_model_loader.py      # Model loading tests
│   └── test_preprocessing.py     # Preprocessing tests
├── Dockerfile                    # Docker image configuration
├── requirements-docker.txt       # Docker dependencies
├── requirements.txt              # Project dependencies
└── README.md
```

Dataset files and model checkpoints are excluded from version control. See `.gitignore` for the excluded paths and download instructions for the model checkpoint above.

## Dataset

The dataset used in this project consists of **2,000 original identity card images** obtained from the [Indonesian ID Card Dummy Dataset](https://huggingface.co/datasets/cloverx-id/indonesian-id-card-dummy).

The images are used to construct a four-class image quality classification dataset:

- `good`
- `blur`
- `low_light`
- `glare`

### Dataset Splitting

The original images were split into training, validation, and test sets before applying image augmentation.

| Dataset | Images | Split Ratio |
|---|---:|---:|
| Training | 1,280 | 64% |
| Validation | 320 | 16% |
| Test | 400 | 20% |
| **Total** | **2,000** | **100%** |

The dataset was split using `train_test_split` with `random_state=42`. Splitting before augmentation helps prevent data leakage between the training, validation, and test sets.

### Image Augmentation

Image augmentation was used to generate variations representing common image quality issues.

The augmentation techniques include:

- **Blur Augmentation:** Simulates out-of-focus or blurred images.
- **Low-Light Augmentation:** Simulates images captured under insufficient lighting.
- **Glare Augmentation:** Simulates reflections and excessive brightness on document surfaces.

Random variations are applied during augmentation to create more diverse training examples.

## Training and Evaluation

### Training Configuration

The model was trained using PyTorch with a transfer learning approach based on pretrained MobileNetV3-Small.

The backbone feature extractor was frozen during training, allowing the model to focus on learning the custom classification head for the four target classes.

| Configuration | Value |
|---|---|
| Model | MobileNetV3-Small |
| Pretrained Weights | ImageNet |
| Framework | PyTorch |
| Loss Function | CrossEntropyLoss |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 16 |
| Maximum Epochs | 50 |
| Backbone | Frozen |
| Training Device | CUDA if available, otherwise CPU |
| Model Selection | Lowest validation loss |

The model was evaluated on the validation set after each training epoch. The checkpoint with the lowest validation loss was saved and used for final evaluation.

### Evaluation Metrics

The final model was evaluated on the held-out test set using the following metrics:

- **Accuracy:** Measures the proportion of correctly classified images.
- **Macro Precision:** Calculates precision independently for each class and takes the unweighted average.
- **Macro Recall:** Calculates recall independently for each class and takes the unweighted average.
- **Macro F1-Score:** Calculates the F1-score for each class and takes the unweighted average.
- **Confusion Matrix:** Visualizes correct predictions and misclassifications across all four classes.
- **Classification Report:** Provides precision, recall, F1-score, and support for each individual class.

Macro-averaged metrics give equal importance to all four classes when calculating the overall performance.

### Evaluation Results

The best model checkpoint was selected based on the lowest validation loss and evaluated on the held-out test set.

The selected checkpoint was obtained at epoch 31, with a validation loss of 0.0527.

#### Overall Performance

| Metric | Score |
|---|---:|
| Accuracy | 97.88% |
| Macro Precision | 97.92% |
| Macro Recall | 97.88% |
| Macro F1-Score | 97.87% |

#### Per-Class Performance

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Blur | 100.00% | 100.00% | 100.00% |
| Glare | 97.91% | 93.50% | 95.65% |
| Good | 93.78% | 98.00% | 95.84% |
| Low Light | 100.00% | 100.00% | 100.00% |

The model achieved strong classification performance across all four classes. However, glare had the lowest recall, indicating that some glare images were incorrectly classified as good.

Further investigation of misclassified samples may help identify challenging glare patterns and improve class discrimination.

## Quantization and Benchmarking

To explore model optimization for deployment, static INT8 quantization was performed and compared against the original FP32 model.

The experiment evaluates the trade-off between model size, inference latency, throughput, and classification performance.

### Benchmark Configuration

| Configuration | Value |
|---|---|
| Evaluation Device | CPU |
| Batch Size | 1 |
| Test Images | 1,600 |
| Quantization Method | Static INT8 |

### FP32 vs INT8 Comparison

| Metric | FP32 | INT8 |
|---|---:|---:|
| Accuracy | 97.81% | 25.13% |
| Macro F1-Score | 97.81% | 10.27% |
| Mean Latency | 25.51 ms | 16.72 ms |
| Throughput | 39.20 images/s | 59.82 images/s |
| Model Size | 6.21 MB | 2.00 MB |

### Results and Analysis

The INT8 model achieved approximately 67.8% smaller model size and 34.5% lower inference latency compared to the FP32 model in this CPU benchmark.

However, quantization caused a substantial drop in classification performance, with accuracy decreasing from 97.81% to 25.13%.

These results demonstrate the trade-off between model efficiency and prediction quality. Although INT8 improved inference efficiency, its classification performance was insufficient for the intended application.

Therefore, the FP32 model was selected for deployment to prioritize classification reliability.

All benchmark measurements were conducted on CPU with a batch size of 1 using the same test dataset.

## API Documentation

The model is exposed through a REST API built with FastAPI.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks API and model availability. |
| POST | `/predict` | Accepts an image file and returns its predicted quality class. |

### Health Check

Checks whether the API is running and the model has been loaded successfully.

**Request:**

```http
GET /health
```

**Example Response:**

```json
{
  "status": "ok",
  "model_loaded": true
}
```

### Image Prediction

Accepts an image file through multipart form data and returns the predicted image quality class and confidence score.

**Request:**

```http
POST /predict
Content-Type: multipart/form-data
```

**Example Response:**

```json
{
  "predicted_class": "good",
  "confidence": 0.9922419786453247
}
```

The `predicted_class` field represents the highest-probability class, while `confidence` represents the model's Softmax probability for that prediction.

**Upload Validation:**

- Maximum upload size: 10 MB.
- Empty files are rejected.
- Invalid or unsupported image files are rejected.
- Image decoding and preprocessing are handled using Pillow and the shared model preprocessing pipeline.

### Supported Classes

| Class | Description |
|---|---|
| `good` | Image with acceptable visual quality. |
| `blur` | Image affected by blur. |
| `low_light` | Image captured under insufficient lighting. |
| `glare` | Image affected by reflections or excessive brightness. |

### API Interface

Interactive API documentation is available through Swagger UI:

```text
http://localhost:8000/docs
```

## Installation and Usage

### Prerequisites

Make sure the following tools are installed:

- Python 3.11
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/rafiqiraihan/id-card-image-quality-classifier.git

cd id-card-image-quality-classifier
```

#### Download Model Checkpoint

The pretrained model checkpoint is not included in this repository.

Download `best_model.pth` from the following link:

**Model Checkpoint:** https://huggingface.co/rafiqiraihan/id-card-image-quality-classifier

After downloading, place the checkpoint inside the `checkpoints/` directory:

```text
checkpoints/
└── best_model.pth
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment:

**Windows (PowerShell):**

```powershell
venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the API

```bash
uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## Docker Deployment

The application can also be deployed using Docker.

### 1. Build Docker Image

```bash
docker build -t id-card-image-quality-classifier .
```

### 2. Run Docker Container

```bash
docker run -d \
  --name id-card-quality-api \
  -p 8000:8000 \
  id-card-image-quality-classifier
```

### 3. Verify the Deployment

Check whether the container is running:

```bash
docker ps
```

Check the application logs:

```bash
docker logs id-card-quality-api
```

### 4. Access the API

Once the container is running, access the API at:

- API: `http://localhost:8000`
- Swagger UI: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

### 5. Stop the Container

```bash
docker stop id-card-quality-api
docker rm id-card-quality-api
```

## Limitations

Despite achieving strong classification performance, this project has several limitations that should be considered when interpreting the results and deploying the model.

### Dataset Limitations

- The dataset is based on dummy Indonesian identity card images and may not fully represent real-world identity document captures.
- The dataset contains 2,000 original images, which may not cover the diversity of devices, environments, and image capture conditions encountered in production.
- Synthetic augmentation is used to simulate blur, low-light, and glare conditions. These transformations may not fully capture the complexity of real-world image quality issues.

### Model Limitations

- The model is designed to classify only four image quality categories: `good`, `blur`, `low_light`, and `glare`.
- It does not perform document authenticity verification, identity validation, fraud detection, or document tampering detection.
- The MobileNetV3-Small backbone was frozen during training, meaning only the classification head was trained on the target dataset.
- The model has not been evaluated on an independent external dataset, so its ability to generalize to unseen real-world data remains uncertain.

### Evaluation Limitations

- Test performance was measured using the held-out test split derived from the same source dataset.
- The `glare` class achieved a lower recall (93.50%) compared to the other classes, indicating that some glare images were incorrectly classified as `good`.
- Further evaluation using real-world identity document images is necessary to assess practical performance.

### Deployment and Optimization Limitations

- Static INT8 quantization significantly reduced classification performance, making the quantized model unsuitable for the current deployment use case.
- The FP32 model was selected for deployment based on its substantially better classification performance.
- Benchmark results were measured on CPU with a batch size of 1 and may differ across hardware and deployment environments.

## Future Improvements

Several improvements can be explored to enhance the model's generalization, classification performance, and deployment efficiency.

### Dataset Improvements

- Expand the dataset with real-world identity document images captured under different lighting conditions, devices, and environments.
- Include more diverse image quality variations to improve robustness against real-world capture conditions.
- Evaluate the model using an independent external dataset.

### Model Improvements

- Experiment with partial or full backbone fine-tuning to improve domain adaptation.
- Explore alternative lightweight architectures for image quality classification.
- Investigate techniques to improve classification performance, particularly for the `glare` class.

### Evaluation Improvements

- Perform more detailed error analysis on misclassified samples.
- Evaluate model robustness against image quality variations not represented in the training dataset.
- Explore confidence calibration to make prediction confidence more reliable.

### Deployment and Optimization Improvements

- Investigate alternative quantization strategies to reduce model size while preserving classification performance.
- Explore inference optimization techniques for different hardware environments.
- Add monitoring and logging to support model performance analysis after deployment.