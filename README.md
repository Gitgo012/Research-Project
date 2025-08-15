# Deep Learning on Embedded Devices Research Project

This repository contains research on deploying deep learning models on microcontrollers, specifically focusing on the Arduino Nano 33 BLE Sense Rev 2. The project demonstrates a comprehensive pipeline for model optimization and deployment on resource-constrained devices.

## Project Overview

The main goal of this research is to develop a general pipeline for deploying deep learning models on microcontrollers. We explore various optimization techniques including Neural Architecture Search (NAS), pruning, quantization, and hyperparameter tuning to create efficient models that can run on embedded devices.

## Main Research: NAS QAT Autoencoder on ECG 5000

This project performs **anomaly detection on the ECG5000 dataset** using an autoencoder approach. The research is based on the paper: [Embedded Machine Learning: Towards a Low-Cost Intelligent IoT edge](https://ieeexplore.ieee.org/document/9854248).

### Pipeline Overview

Our proposed pipeline consists of the following steps:

1. **Data Collection & Preprocessing**
2. **Model Design with NAS** (Neural Architecture Search)
3. **Pruning**
4. **Hyperparameter Tuning**
5. **QAT** (Quantization-Aware Training)
6. **PTQ** (Post-Training Quantization)
7. **Benchmarking**
8. **Deployment**

### Implementation Files

- **`Autoencoder_with_NAS_(1).ipynb`**: Implements steps 1-4 (Data preprocessing through hyperparameter tuning)
- **`Autoencoder_with_NAS_2nd (2).ipynb`**: Implements steps 5-8 (QAT through deployment)
- **`NAS_QAT_AutoENCODER.ino`**: Arduino sketch for the final deployed model
- **`autoencoder_quant_int8.tflite`**: Quantized TensorFlow Lite model (INT8)
- **`autoencoder_quantized_int8.h`**: Quantized model header file for Arduino

### Model Architecture

![Autoencoder Model Structure](images/NAS%20QAT%20Autoencoder%20structure.png)

_Final optimized autoencoder architecture for ECG5000 dataset_

### Results Comparison

![Comparison with Paper Approach](images/NAS%20QAT%20Comparision%20between%20paper%20result%20and%20our%20approach.png)

_Performance comparison between our optimized approach and the original paper's method_

### Test Results

![Test Sample Actual Output](images/NAS%20QAT%20Autoencoder%20test%20result%20actual%20result.png)
![Test Sample Model Prediction](images/NAS%20QAT%20Autoencoder%20test%20result%20predicted%20result.png)

_Model performance on test samples showing actual vs. predicted outputs_

## Additional Projects

### IMU Classifier

A basic flex-punch classification model for the Arduino Nano 33 BLE Sense Rev 2:

- **`IMU_Classifier.ino`**: Main Arduino sketch
- **`model.h`**: Trained model weights and architecture

![IMU Classifier Serial Monitor](images/Arduino%20IMU%20Classifier%20result.png)

_Serial monitor output showing IMU classification results_

### Keyword Spotting

A keyword detection model for embedded speech recognition:

- **`KWS-2.ino`**: Arduino sketch for keyword spotting
- **`model.h`**: Trained keyword spotting model

## Hardware Requirements

- **Arduino Nano 33 BLE Sense Rev 2**
- USB-C cable for programming and power
- Computer with Arduino IDE or similar development environment

## Key Features

- **Neural Architecture Search**: Automated model architecture optimization
- **Model Pruning**: Reduction of model parameters for efficiency
- **Quantization**: INT8 quantization for reduced memory footprint
- **Hyperparameter Optimization**: Automated tuning for optimal performance
- **TensorFlow Lite Integration**: Optimized model format for embedded devices
- **Real-time Inference**: Sub-100ms inference times on microcontroller

## Research Contributions

1. **General Pipeline**: Developed a comprehensive approach for deploying DL models on MCUs
2. **NAS Integration**: Applied Neural Architecture Search to embedded model optimization
3. **Quantization Strategy**: Combined QAT and PTQ for optimal model compression
4. **Benchmarking Framework**: Established metrics for embedded model performance
5. **Practical Deployment**: Successfully deployed optimized models on Arduino Nano 33 BLE Sense

## Getting Started

1. Clone this repository
2. Open the Jupyter notebooks in the `NAS QAT Autoencoder on ECG 5000` folder
3. Follow the pipeline steps in order (notebook 1, then notebook 2)
4. Use the generated Arduino files for deployment
5. Explore the additional projects for basic model examples

## Dependencies

- TensorFlow 2.x
- TensorFlow Lite
- NumPy
- Pandas
- Matplotlib
- Arduino IDE
- TensorFlow Lite for Microcontrollers

## License

This project is for research purposes. Please cite appropriately if using this work in your research.

## References

1. [Embedded Machine Learning: Towards a Low-Cost Intelligent IoT edge](https://ieeexplore.ieee.org/document/9854248) - IEEE paper that served as the foundation for this research


## License

This project is licensed under the MIT License
