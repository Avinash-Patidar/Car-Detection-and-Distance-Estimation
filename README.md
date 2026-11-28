# Real-Time Car Detection and Monocular Distance Estimation Using YOLOv8

A computer vision project that detects cars in images using a custom-trained **YOLOv8n object detection model** and estimates the distance of each detected car using **monocular camera geometry**.

The project uses the **KITTI dataset**, trains YOLOv8n on 8 object classes, evaluates the trained model specifically for cars, and finally detects cars in unseen images while estimating their approximate distance in meters.

---

## Project Overview

The main objective of this project is to build a computer vision system capable of:

1. Detecting cars from an image.
2. Identifying the location of each car using bounding boxes.
3. Estimating the distance of each detected car from the camera.
4. Displaying the estimated distance directly on the image.

The project combines two major techniques:

- **YOLOv8n** → Car/object detection
- **Monocular distance estimation** → Approximate distance calculation using camera geometry

### Overall Pipeline

KITTI Dataset
      ↓
Dataset Preparation
      ↓
Train/Validation Split Verification
      ↓
YOLOv8n Pretrained Model
      ↓
Training on 8 KITTI Classes
      ↓
Best Model (best.pt)
      ↓
Car-specific Evaluation
      ↓
Unseen Image
      ↓
Car Detection
      ↓
Bounding Box Width
      ↓
Monocular Distance Estimation
      ↓
Distance Displayed in Meters

---

## Features

- Car detection using YOLOv8n
- Training on the KITTI dataset
- Multi-class object detection with 8 KITTI classes
- Car-specific model evaluation
- Detection on unseen images
- Monocular distance estimation
- Bounding-box visualization
- Distance labels displayed directly on detected cars
- Detection results saved as image files
- Google Colab and Google Drive based development workflow
- GPU-accelerated training using NVIDIA Tesla T4

---

## Project Demo

The following animation demonstrates the working concept of the project:

- YOLOv8n-based car detection
- Car bounding boxes
- Detection confidence
- Monocular distance estimation
- Distance calculation using bounding-box width

![YOLOv8n Car Detection and Distance Estimation Demo](Demo/car_distance_estimation_demo.gif)

### Demo Code

The Python script used to generate this demonstration is available here:

![YOLOv8n Car Detection and Distance Estimation Generate Demo](Demo/car_distance_estimation_demo.py)

---

## Technologies Used

| Technology              | Purpose                               |
|-------------------------|---------------------------------------|
| Python                  | Main programming language             |
| YOLOv8n                 | Object detection                      |
| Ultralytics             | YOLO framework/package                |
| OpenCV (`cv2`)          | Image processing and annotation       |
| Matplotlib              | Image visualization                   |
| PyYAML (`yaml`)         | Dataset configuration                 |
| Google Colab            | Development and training environment  |
| Google Drive            | Dataset/model/output storage          |
| KITTI Dataset           | Training and validation data          |
| PyTorch                 | Deep learning backend                 |

---

## Dataset

This project uses the **KITTI dataset** for object detection.

The dataset is already divided into:

- **80% Training Set**
- **20% Validation/Test Set**

### Dataset Statistics

| Dataset         | Number of Images |
|-----------------|------------------|
| Training        | 5,985            |
| Validation/Test | 1,496            |
| **Total**       | **7,481**        |

The dataset contains the following 8 classes:

| Class ID | Class Name     |
|----------|----------------|
| 0        | car            |
| 1        | van            |
| 2        | truck          |
| 3        | pedestrian     | 
| 4        | person_sitting |
| 5        | cyclist        |
| 6        | tram           |
| 7        | misc           |

### Dataset Structure

Dataset/
└── kitti_dataset/
    ├── images/
    │   ├── train/
    │   └── val/
    │
    ├── labels/
    │   ├── train/
    │   └── val/
    │
    └── kitti.yaml

---

## Project Structure

The final local/GitHub project is organized as follows:

Car-Detection-and-Distance-Estimation/
│
├── Dataset/
│   └── kitti_dataset/
│       ├── images/
│       │   ├── train/
│       │   └── val/
│       │
│       ├── labels/
│       │   ├── train/
│       │   └── val/
│       │
│       └── kitti.yaml
│
├── YAMLConfiguration/
│   └── kitti_car.yaml
│
├── TrainedModel/
│   └── car_distance_project/
│       └── multi_class_detector/
│           └── weights/
│               └── best.pt
│
├── Notebook/
│   └── Car_Detection_and_Distance_Estimation.ipynb
│
├── UnseenData/
│   └── 10 PNG images for testing
│
├── DetectionResults/
│   └── 6 PNG detection result images
|
├── Demo/
│   ├── car_distance_estimation_demo.gif
│   └── car_distance_estimation_demo.py
|
└── README.md

### Important Files and Folders

**`Dataset/`**  
Contains the KITTI training and validation images and their corresponding labels.

**`YAMLConfiguration/kitti_car.yaml`**  
Contains the YOLO dataset configuration, including dataset path, training/validation folders, and class names.

**`TrainedModel/`**  
Contains the trained YOLOv8 model.

**`best.pt`**  
The best-performing trained model checkpoint used for final evaluation and inference.

**`Notebook/`**  
Contains the complete Google Colab/Jupyter Notebook containing the project implementation.

**`UnseenData/`**  
Contains images that are used to test the trained model on previously unseen data.

**`DetectionResults/`**  
Contains saved output images showing detected cars and estimated distances.

---

## Project Implementation

### Step 1 — Import Required Libraries

The project starts by importing the required Python libraries.

```python
import os, glob, random, yaml
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO
```

#### Purpose

- `os` → File and directory operations
- `glob` → Finding files using patterns
- `random` → Random operations
- `yaml` → Creating and reading YAML configuration files
- `cv2` → Image processing and drawing
- `matplotlib.pyplot` → Image visualization
- `YOLO` → YOLO model interface provided by Ultralytics

---

### Step 2 — Mount Google Drive

Since the project was developed using Google Colab, Google Drive was mounted to access the dataset, configuration files, trained model, and outputs.

```python
from google.colab import drive
drive.mount('/content/drive')
```

This allows the project to access files stored in Google Drive from the Colab environment.

---

### Step 3 — Data Preparation

A YOLO YAML configuration file was created so that the model knows:

1. Where the dataset is located.
2. Where the training images are located.
3. Where the validation images are located.
4. What each class ID represents.

```python
DATASET_PATH = "/content/drive/MyDrive/Dataset/kitti_dataset"

kitti_config = {
    "path": DATASET_PATH,
    "train": "images/train",
    "val": "images/val",
    "names": {
        0: "car",
        1: "van",
        2: "truck",
        3: "pedestrian",
        4: "person_sitting",
        5: "cyclist",
        6: "tram",
        7: "misc"
    }
}

YAML_PATH = "/content/drive/MyDrive/YAMLConfiguration/kitti_car.yaml"

with open(YAML_PATH, "w") as f:
    yaml.dump(kitti_config, f)

print("Dataset YAML prepared at", YAML_PATH)
```

#### Output

Dataset YAML prepared at /content/drive/MyDrive/YAMLConfiguration/kitti_car.yaml

The resulting YAML file provides the dataset configuration required by YOLO.

---

### Step 4 — Verify the Training and Validation Split

The dataset was already pre-split into training and validation folders.

This step verifies the number of images in each folder.

```python
train_images = glob.glob(
    os.path.join(DATASET_PATH, "images/train/*")
)

val_images = glob.glob(
    os.path.join(DATASET_PATH, "images/val/*")
)

print("Dataset Split Verified :")
print(" -> Training Images   : ", len(train_images), "(80%)")
print(" -> Validation/Test Images   : ", len(val_images), "(20%)")
```

#### Output

```text
Dataset Split Verified :
 -> Training Images   :  5985 (80%)
 -> Validation/Test Images   :  1496 (20%)
```

This step **verifies** the existing split; it does not create the split.

---

### Step 5 — Train YOLOv8n on the Dataset

The project uses the pretrained **YOLOv8n (Nano)** model as the base model.

```python
PROJECT_SAVE_PATH = "/content/drive/MyDrive/TrainedModel/car_distance_project"

model = YOLO("yolov8n.pt")

model.train(
    data=YAML_PATH,
    epochs=25,
    imgsz=640,

    # classes=0,
    # Removed so the model learns all 8 KITTI classes

    project=PROJECT_SAVE_PATH,
    name="multi_class_detector"
)

print("Model trained and saved to Google Drive.")
```

#### Training Configuration

| Parameter         | Value                          |
|-------------------|--------------------------------|
| Base Model        | YOLOv8n                        |
| Training Epochs   | 25                             |
| Image Size        | 640                            |
| Training Classes  | 8                              |
| Training Images   | 5,985                          |
| Validation Images | 1,496                          |
| GPU               | NVIDIA Tesla T4                |
| Optimizer         | AdamW (automatically selected) |

The model was trained using all 8 KITTI classes.

The `classes=0` argument was intentionally not used during training so that the model could learn all classes.

#### Model Checkpoints

Training generated:

```text
best.pt
last.pt
```

The `best.pt` checkpoint was selected for subsequent evaluation and inference.

#### Training Result

After 25 epochs:

```text
25 epochs completed in 0.844 hours.
```

The best model achieved the following overall validation performance:

| Class          | Precision | Recall| mAP@50| mAP@50–95 |
|----------------|-----------|-------|-------|-----------|
| All            | 81.8%     | 75.0% | 81.2% | 54.4%     |
| Car            | 90.2%     | 89.0% | 95.0% | 73.4%     |
| Van            | 85.5%     | 81.0% | 89.3% | 66.1%     |
| Truck          | 92.6%     | 89.2% | 95.1% | 73.8%     |
| Pedestrian     | 77.7%     | 59.5% | 71.6% | 37.8%     |
| Person_sitting | 67.0%     | 56.4% | 57.1% | 29.0%     |
| Cyclist        | 82.4%     | 65.1% | 73.3% | 42.3%     |
| Tram           | 80.7%     | 89.2% | 89.6% | 60.8%     |
| Misc           | 78.6%     | 70.6% | 78.6% | 52.0%     |

---

### Step 6 — Evaluate the Trained Model for Cars

After training, the best checkpoint is loaded and evaluated on the validation set.

The evaluation is intentionally restricted to **class 0 — car**.

```python
PROJECT_SAVE_PATH = "/content/drive/MyDrive/TrainedModel/car_distance_project"

BEST_MODEL_PATH = os.path.join(
    PROJECT_SAVE_PATH,
    "multi_class_detector/weights/best.pt"
)

trained_model = YOLO(BEST_MODEL_PATH)

YAML_PATH = "/content/drive/MyDrive/YAMLConfiguration/kitti_car.yaml"

metrics = trained_model.val(
    data=YAML_PATH,
    classes=[0]
)

print("Model Accuracy Metrics (Cars Only) :")
print(" -> Precision : ", round(metrics.box.mp * 100, 2), "%")
print(" -> Recall    : ", round(metrics.box.mr * 100, 2), "%")
print(" -> mAP@50    : ", round(metrics.box.map50 * 100, 2), "%")
```

#### Car-Specific Evaluation

The validation set contained:

- **1,496 images**
- **5,716 car instances**
- **0 background-only images**
- **0 corrupt images**

#### Final Car Detection Results

| Metric        | Score      |
|---------------|------------|
| **Precision** | **93.64%** |
| **Recall**    | **86.76%** |
| **mAP@50**    | **94.95%** |
| **mAP@50–95** | **73.30%** |

#### Metric Explanation

**Precision**  
Measures how many of the predicted car detections are actually cars.

**Recall**  
Measures how many of the actual cars in the validation dataset were successfully detected.

**mAP@50**
Measures the overall object detection performance using an IoU threshold of 0.50.

Here **mAP** stands for **Mean Average Precision**, it is a commonly used object-detection evaluation metric.

**mAP@50–95**  
Measures detection performance across stricter IoU thresholds from 0.50 to 0.95.

Here **IoU** stands for **Intersection over Union**, **IoU** measures the overlap between a predicted bounding box and the ground-truth bounding box.

---

### Step 7 — Car Detection and Monocular Distance Estimation

After training and evaluation, the model is tested on a new unseen image.

```python
img_path = "/content/drive/MyDrive/UnseenData/cars_with_buses_one.png"

FOCAL_LENGTH = 721.5
REAL_CAR_WIDTH = 1.8
```

The trained model detects only cars:

```python
results = trained_model(
    img,
    classes=[0],
    conf=0.5
)
```

Here:

- `classes=[0]` → detects only the `car` class.
- `conf=0.5` → uses 0.5 as the confidence threshold.

#### Distance Estimation Formula

The distance is estimated using the pinhole camera model.

Distance = (Real Object Width × Focal Length) / Object Width in Pixels

For this project:

Distance = (1.8 × 721.5) / Pixel Width

Therefore:

Distance = 1298.7 / Pixel Width

Where:

- **Real Object Width = 1.8 meters**
- **Focal Length = 721.5 pixels**
- **Pixel Width = Width of the detected car's bounding box in pixels**

**Bounding Box**

A rectangular region around a detected object.

(x1, y1) ───────── (x2, y1)
   │                   │
   │       CAR         │
   │                   │
(x1, y2) ───────── (x2, y2)

Bounding Box have four coordinates (x1, y1, x2, y2).

So, we use those coordinates to calculate the detected object width in pixels by using :

Pixel Width = x2 - x1

#### How It Works

Input Image
     ↓
YOLOv8n detects car
     ↓
Bounding Box
     ↓
Measure bounding-box width in pixels
     ↓
Apply pinhole-camera formula
     ↓
Estimated distance in meters
     ↓
Display distance on image

#### Example

If a detected car has a bounding-box width of 100 pixels:

Distance = (1.8 × 721.5) / 100

Distance = 12.987 meters

So the estimated distance would be approximately : 12.99 m

#### Unseen Data Testing

The model was tested on previously unseen images that were not used during training.

##### Input Images

![Unseen Image 1](UnseenData/cars_with_buses_one.png)

##### Detected Results

The trained YOLOv8n model detects cars and estimates their approximate distance from the camera.

![Detection Result 1](DetectedResults/Screenshot183646.png)

The final system successfully detected **4 cars** in the demonstrated unseen image and estimated their distances as:

- **8.07 m**
- **16.87 m**
- **19.98 m**
- **39.35 m**

The buses visible in the image were not treated as car detections because the final inference was restricted to:

```python
classes=[0]
```

where class `0` represents `car`.

#### Output Visualization

For every detected car:

- A bounding box is drawn around the car.
- The estimated distance is displayed above the bounding box.
- The processed image is displayed using Matplotlib.
- The output is saved as an image.

```python
cv2.imwrite("predicted_distance.jpg", img)
```

OpenCV uses BGR image ordering, while Matplotlib expects RGB, so the image is converted before displaying:

```python
plt.imshow(
    cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
)
```
---

### Important Distance Estimation Limitation

The distance calculation is a **monocular approximation**.

It assumes:

- A known average real-world car width of **1.8 meters**
- A known camera focal length of **721.5 pixels**
- The detected bounding-box width represents the apparent width of the car

Because real cars have different physical dimensions and bounding boxes may not perfectly match the physical vehicle width, the calculated distance should be considered an **estimated distance**, not a precise measurement.

---
---

## Training vs Final Application

An important part of this project is the distinction between **training** and **final inference**.

### During Training

The model learns all 8 KITTI classes:

car
van
truck
pedestrian
person_sitting
cyclist
tram
misc

### During Validation/Evaluation

The trained model is evaluated only for:

class 0 → car

### During Final Inference

The model again detects only:

class 0 → car

This allows the final application to focus specifically on car detection and distance estimation.

---

## Project Components

The project can be divided into two major components.

### 1. Object Detection

YOLOv8n is responsible for:

- Detecting cars
- Producing bounding boxes
- Providing confidence scores
- Identifying the detected object class

### 2. Distance Estimation

The distance-estimation component is separate from YOLO.

It uses:

- Detected bounding-box width
- Assumed real car width
- Camera focal length
- Pinhole camera geometry

---

## Final Project Results

#### Dataset

Training Images     : 5,985
Validation Images   : 1,496
Total Images        : 7,481

#### Training

Model               : YOLOv8n
Epochs              : 25
Image Size          : 640
Classes             : 8
GPU                 : NVIDIA Tesla T4

#### Car Detection Performance

Precision            : 93.64%
Recall               : 86.76%
mAP@50               : 94.95%
mAP@50–95            : 73.30%

#### Final Unseen Image Test

Cars detected        : 4

Example estimated distances:

8.07 m
16.87 m
19.98 m
39.35 m

---

## Project Category

This project combines:

- **Artificial Intelligence**
- **Machine Learning**
- **Deep Learning**
- **Computer Vision**
- **Object Detection**
- **Monocular Distance Estimation**

The core deep-learning component is YOLOv8-based object detection, while distance estimation is performed using computer-vision geometry.

---

## Future Improvements

Possible future improvements include:

- Training for more epochs
- Using a larger or more powerful YOLO model
- Improving distance-estimation accuracy
- Using actual camera calibration parameters for each image
- Accounting for different vehicle widths
- Testing on video streams instead of individual images
- Real-time distance estimation from a camera
- Tracking detected vehicles across video frames
- Improving robustness under different lighting and weather conditions
- Comparing estimated distances with ground-truth distances

---

## Model Architecture

**Model Name : YOLOv8**

YOLOv8 is a real-time object-detection model developed by Ultralytics. It is a deep-learning model from Ultralytics used for computer-vision tasks, especially real-time object detection.

**YOLO** stands for **You Only Look Once**

YOLOv8 provides several model sizes:

YOLOv8n → Nano
YOLOv8s → Small
YOLOv8m → Medium
YOLOv8l → Large
YOLOv8x → Extra Large

In our project, we use the lightweight YOLOv8n model that provides a good balance between speed and accuracy, train it on the KITTI dataset, and then filter the predictions to class 0, which represents cars.

It takes an image as input and predicts object classes, confidence scores, and bounding boxes. 

For example, given a road image:
The basic idea is that the model processes an image and predicts what objects are present and where they are in a single detection pipeline.
             
             Input Image
                  ↓
               YOLOv8
                  ↓
       ┌──────────┼──────────┐
       ↓          ↓          ↓
      Car       Person      Truck
       ↓
 Bounding Box + Confidence Score + Class

For a detected object(Car), conceptually we get:

Class            → car
Confidence Score → 0.92
Bounding box     → (x1, y1, x2, y2)

**Bounding Box**

A rectangular region around a detected object.

(x1, y1) ───────── (x2, y1)
   │                   │
   │       CAR         │
   │                   │
(x1, y2) ───────── (x2, y2)

Bounding Box have four coordinates (x1, y1, x2, y2).

So, we use those coordinates to calculate the detected object width in pixels by using :

Pixel Width = x2 - x1

The detected bounding-box width (Pixel Width) is then used for monocular distance estimation.

The distance is estimated using the pinhole camera model.

Distance = (Real Object Width × Focal Length) / Object Width in Pixels

Where:

- **Real Object Width = 1.8 meters**
- **Focal Length = 721.5 pixels**
- **Object Width in Pixels (Pixel Width) = Width of the detected car's bounding box in pixels**

---

## Author

**Avinash Patidar**

---

## Conclusion

This project demonstrates an end-to-end computer vision pipeline for **car detection and monocular distance estimation**.

A pretrained YOLOv8n model is fine-tuned on the KITTI dataset using eight object classes. After training, the model is evaluated specifically for car detection and achieves a **93.64% Precision, 86.76% Recall, and 94.95% mAP@50**.

The trained model is then applied to unseen images, where detected car bounding boxes are used with a pinhole-camera-based formula to estimate the approximate distance of each car from the camera.

The project therefore combines **deep-learning-based object detection** with **classical computer-vision geometry** to create a practical car detection and distance estimation system.

---

## Running the Project

### 1. Clone the Repository

```bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd Car-Detection-and-Distance-Estimation
```

### 2. Install Dependencies

```bash
pip install ultralytics opencv-python matplotlib pyyaml
```

The project can be run using a Python/Jupyter environment with the required dependencies installed.

For the original training workflow, the project was developed using **Google Colab with GPU acceleration**.

### 3. Open the Notebook

Open:

```text
Notebook/Car_Detection_and_Distance_Estimation.ipynb
```

The notebook contains the complete implementation.

The notebook was originally developed in Google Colab and therefore contains **Google Drive-specific absolute paths**.

When running the project locally, update the paths to match the local repository structure.

---

## Google Colab Setup

The original project was developed using Google Colab.

The original workflow uses Google Drive paths such as:

```text
/content/drive/MyDrive/Dataset/kitti_dataset
```

and:

```text
/content/drive/MyDrive/YAMLConfiguration/kitti_car.yaml
```

Google Drive was mounted using:

```python
from google.colab import drive

drive.mount('/content/drive')
```

If running the notebook in Google Colab, the dataset and model paths should be configured according to the location of the files in the user's Google Drive.

---

## Important Notes About the GitHub Version

The notebook was originally developed in Google Colab and therefore contains **Google Drive-specific absolute paths**.

For example:

```text
/content/drive/MyDrive/...
```

These paths will not automatically work on another local computer.

When running the project locally, update the paths to match the local repository structure.

For example:

```text
Dataset/kitti_dataset
YAMLConfiguration/kitti_car.yaml
TrainedModel/car_distance_project/multi_class_detector/weights/best.pt
UnseenData/
```

The GitHub repository should therefore be considered the organized project version, while the original notebook preserves the Colab-based development workflow.

---