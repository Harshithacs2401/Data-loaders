# 📦 Multi-Level Computer Vision Data Loaders

<p align="center">

**A Modular Framework for Annotation Parsing, Data Processing & Tensor Conversion**

</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue?logo=python" />
  <img src="https://img.shields.io/badge/PyTorch-Tensor%20Conversion-ee4c2c?logo=pytorch" />
  <img src="https://img.shields.io/badge/Domain-Computer%20Vision-purple" />
  <img src="https://img.shields.io/badge/Focus-Data%20Engineering-orange" />
</p>

---

## 📌 Overview

**Multi-Level Computer Vision Data Loaders** is a Python-based framework designed to process different levels of computer vision data representations through dedicated annotation parsers and tensor conversion modules.

Computer vision applications work with different forms of structured data, ranging from image-level information and object annotations to keypoints, pixel-level labels, dense maps, and 3D point clouds.

This framework organizes these data representations into independent modules, providing separate implementations for parsing annotation data and converting the extracted information into tensor-compatible formats.

The primary objective is to create a reusable and modular data preparation framework that can support different computer vision and deep learning workflows.

## 🎯 Key Objectives

- Develop a modular computer vision data processing framework.
- Support multiple annotation and data representation levels.
- Implement format-specific annotation parsers.
- Convert parsed data into tensor representations.
- Separate parsing logic from tensor conversion logic.
- Organize processing components into reusable modules.
- Maintain centralized configuration through YAML.
- Support different computer vision data preparation requirements.

---

## 🏗️ System Architecture

The framework follows a modular two-stage processing approach.

```text
                 INPUT DATA
                      |
                      ▼
               CONFIGURATION
                      |
                      ▼
               DATA FORMAT
               IDENTIFICATION
                      |
                      ▼
              ANNOTATION PARSER
                      |
          ┌───────────┼───────────┐
          ▼           ▼           ▼
       IMAGE        OBJECT      KEYPOINT
       LEVEL        LEVEL        POSE
          |           |           |
          └───────────┼───────────┘
                      |
          ┌───────────┼───────────┐
          ▼           ▼           ▼
       PIXEL        DENSE       3D POINT
       LEVEL         MAP         CLOUD
          |           |           |
          └───────────┼───────────┘
                      |
                      ▼
              TENSOR CONVERSION
                      |
                      ▼
              TENSOR REPRESENTATION
                      |
                      ▼
             DOWNSTREAM ML/DL TASKS
```

## 🧩 Supported Data Representations

The repository contains nine dedicated data processing modules.

| Module | Processing Level |
|---|---|
| `image_level` | Image-level representations |
| `object_level` | Object-level representations |
| `object_shape_level` | Object shape representations |
| `pixel_level` | Pixel-level representations |
| `keypoint_pose` | Keypoint and pose representations |
| `keypoint_pose_level` | Keypoint pose-level representations |
| `dense_map` | Dense map representations |
| `dense_map_level` | Dense map-level representations |
| `3d_point_cloud_level` | 3D point cloud representations |

---

## 📂 Repository Structure

```text
Data-loaders-main/
│
├── config.yaml
├── dependency.py
├── LICENSE
├── main.py
├── test.py
│
├── .vscode/
│   └── settings.json
│
└── formates/
    │
    ├── 3d_point_cloud_level/
    │   ├── parser_3d.py
    │   └── tensor_conversion_3d.py
    │
    ├── dense_map/
    │   ├── parser_DM.py
    │   └── tensor_conversion_DM.py
    │
    ├── dense_map_level/
    │   ├── parser_DML.py
    │   └── tensor_conversion_DML.py
    │
    ├── image_level/
    │   ├── parser_IL.py
    │   └── tensor_conversion_IL.py
    │
    ├── keypoint_pose/
    │   ├── parser_KP.py
    │   └── tensor_conversion_KP.py
    │
    ├── keypoint_pose_level/
    │   ├── parser_KPL.py
    │   └── tensor_conversion_KPL.py
    │
    ├── object_level/
    │   ├── parser_OL.py
    │   └── tensor_conversion_OL.py
    │
    ├── object_shape_level/
    │   ├── parser_OSL.py
    │   └── tensor_conversion_OSL.py
    │
    └── pixel_level/
        ├── parser_PixL.py
        └── tensor_conversion_PixL.py
```

## 📁 Module Breakdown

### 1. 3D Point Cloud Level

**Directory:** `formates/3d_point_cloud_level/`

Dedicated components for 3D point cloud data processing.

| File | Responsibility |
|---|---|
| `parser_3d.py` | 3D data parsing |
| `tensor_conversion_3d.py` | 3D tensor conversion |

### 2. Dense Map

**Directory:** `formates/dense_map/`

Contains components for processing dense map representations.

| File | Responsibility |
|---|---|
| `parser_DM.py` | Dense map parsing |
| `tensor_conversion_DM.py` | Dense map tensor conversion |

### 3. Dense Map Level

**Directory:** `formates/dense_map_level/`

Dedicated implementation for dense map-level data.

| File | Responsibility |
|---|---|
| `parser_DML.py` | Dense map-level parsing |
| `tensor_conversion_DML.py` | Dense map-level tensor conversion |

### 4. Image Level

**Directory:** `formates/image_level/`

Processes image-level data representations.

| File | Responsibility |
|---|---|
| `parser_IL.py` | Image-level parsing |
| `tensor_conversion_IL.py` | Image-level tensor conversion |

### 5. Keypoint Pose

**Directory:** `formates/keypoint_pose/`

Handles keypoint and pose-related data representations.

| File | Responsibility |
|---|---|
| `parser_KP.py` | Keypoint pose parsing |
| `tensor_conversion_KP.py` | Keypoint pose tensor conversion |

### 6. Keypoint Pose Level

**Directory:** `formates/keypoint_pose_level/`

Provides separate processing components for keypoint pose-level representations.

| File | Responsibility |
|---|---|
| `parser_KPL.py` | Keypoint pose-level parsing |
| `tensor_conversion_KPL.py` | Keypoint pose-level tensor conversion |

### 7. Object Level

**Directory:** `formates/object_level/`

Handles object-level annotation processing.

| File | Responsibility |
|---|---|
| `parser_OL.py` | Object annotation parsing |
| `tensor_conversion_OL.py` | Object tensor conversion |

### 8. Object Shape Level

**Directory:** `formates/object_shape_level/`

Processes object shape-related representations.

| File | Responsibility |
|---|---|
| `parser_OSL.py` | Object shape parsing |
| `tensor_conversion_OSL.py` | Object shape tensor conversion |

### 9. Pixel Level

**Directory:** `formates/pixel_level/`

Contains components for pixel-level data processing.

| File | Responsibility |
|---|---|
| `parser_PixL.py` | Pixel-level annotation parsing |
| `tensor_conversion_PixL.py` | Pixel-level tensor conversion |

---

## 🔄 Data Processing Pipeline

The framework organizes processing into the following stages:

**01. Input Data**

Receive the computer vision data and its associated annotation information.

**02. Configuration**

Load processing configurations from `config.yaml`.

**03. Format Selection**

Identify the relevant data representation and corresponding processing module.

**04. Annotation Parsing**

Execute the dedicated parser to extract structured information.

**05. Data Preparation**

Prepare the parsed information for tensor conversion.

**06. Tensor Conversion**

Convert the parsed representation into tensor-compatible data.

**07. Output**

Generate structured tensor representations for downstream machine learning and deep learning applications.

### Parser and Conversion Architecture

Each supported format follows an independent implementation pattern:

```text
       Input Annotation
              |
              ▼
        Format Parser
              |
              ▼
       Parsed Data
              |
              ▼
      Tensor Conversion
              |
              ▼
      Tensor Representation
```

## ⚙️ Configuration Management

The framework includes a centralized configuration file:

`config.yaml`

This file provides the configuration entry point for the processing pipeline.

The exact configuration parameters and supported options are determined by the implementation.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| PyTorch | Tensor representation |
| NumPy | Numerical data processing |
| YAML | Configuration management |

## 🚀 Installation & Setup

### Prerequisites

- Python 3.9 or compatible version
- pip
- Git
- PyTorch

### 1. Clone Repository

```bash
git clone https://github.com/your-username/Data-loaders.git
```

### 2. Navigate to Project

```bash
cd Data-loaders-main
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

Install PyTorch using the official installation instructions:

https://pytorch.org/get-started/locally/

Install additional dependencies:

```bash
pip install numpy pyyaml
```

## ▶️ Execution

### Run Main Application

```bash
python main.py
```

### Run Testing

```bash
python test.py
```

The exact execution arguments, input requirements, and output structure depend on the implementation of the respective scripts.

## 💡 Potential Applications

The supported data representations can be used in different computer vision workflows:

- Image classification data preparation.
- Object detection data processing.
- Image segmentation dataset preparation.
- Keypoint detection.
- Human pose estimation.
- Dense prediction tasks.
- 3D point cloud processing.
- Deep learning dataset preparation.

## 🔮 Future Enhancements

- Implement a unified parser interface.
- Introduce standardized tensor output structures.
- Add annotation format validation.
- Implement data integrity checks.
- Add batch-based processing.
- Introduce parallel processing for large datasets.
- Optimize tensor conversion performance.
- Add data visualization and debugging utilities.
- Implement processing time and memory benchmarks.
- Integrate directly with model training pipelines.

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository.
2. Create a feature branch.
3. Implement your changes.
4. Commit your changes.
5. Submit a pull request.

## 📄 License

Refer to the `LICENSE` file included in this repository for licensing information.

---

## 👩‍💻 Author

**Harshitha CS**

- GitHub: [Harshithacs2401](https://github.com/Harshithacs2401)
- LinkedIn: [Connect on LinkedIn](https://www.linkedin.com/in/harshitha-cs-959b6a222/)

---

<p align="center">

**Building reusable data processing components for scalable computer vision and deep learning workflows.**

⭐ If you find this project useful, consider giving it a star!

</p>
